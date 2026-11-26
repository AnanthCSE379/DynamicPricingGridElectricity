"""Single-model Residual PPO for 7-day pricing (no multi-seed, no greedy)."""

import argparse
import json
import os
from pathlib import Path
import time

import gymnasium as gym
import matplotlib
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from norway_energy_crisis.clean_data import ROOT, digest, require
from norway_energy_crisis.preprocess import PreparedData
from norway_energy_crisis.capacity.scenarios import calibrate
from norway_energy_crisis.dqn.environment import append_history
from .engine import ResponseEngine
from .environment import EpisodeProvider, ReferenceCache
from .io import save_json
from .objective import (
    EPISODE_DAYS,
    HORIZON,
    JUMP_WEIGHT,
    NORMALIZATION,
    REWARD_SCALE,
    household_costs,
    jump_cost,
    score_trajectory,
    state_weights,
    stress_cost,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HIST_WINDOW = 12
LOOKAHEAD_WINDOW = 12
MIN_PRICE = 0.05
MAX_PRICE = 2.00
DEFAULT_MAX_DELTA = 0.65


class ResidualPriceEnv(gym.Env):
    """7-day continuous residual pricing env with compact state & exact shaping.

    - Action: scalar in [-1, 1] mapped to market_price + max_delta * action,
      clipped to [0.05, 2.00] NOK/kWh.
    - Observation: compact ~143-dim causal vector (regional load/price history,
      currently revealed lookahead, calendar, running household bill/energy quantiles).
    - Reward: exact hourly grid + jump penalties plus exact telescoping potential
      deltas for cumulative household energy/charge costs. Summing rewards across
      168 steps equals -REWARD_SCALE * score_trajectory()["cost"] identically.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        provider,
        engine,
        scenarios,
        cache_dir,
        max_delta=DEFAULT_MAX_DELTA,
        episode_indices=None,
    ):
        super().__init__()
        self.provider = provider
        self.engine = engine
        self.scenarios = tuple(scenarios)
        self.max_delta = float(max_delta)
        self.episode_indices = (
            list(episode_indices)
            if episode_indices is not None
            else list(range(len(provider.episodes)))
        )
        self.area_index = provider.area_index
        self.area_masks = tuple(self.area_index == r for r in range(2))
        self.area_weights = np.bincount(self.area_index, minlength=2).astype(
            np.float64
        ) / float(provider.households)
        self.regional_scale = np.array(
            [provider.preprocessor.scales[m].sum() for m in self.area_masks],
            dtype=np.float64,
        )
        self.training_median = float(
            provider.preprocessor.state["price_band_edges"][1]
        )
        self.reference_cache = ReferenceCache(provider, engine, cache_dir)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )
        obs_dim = (
            2 * HIST_WINDOW  # recent regional load ratios
            + 2 * HIST_WINDOW  # recent regional scaled prices
            + 4  # current + 12h mean regional temperatures
            + 2 * LOOKAHEAD_WINDOW  # revealed future regional scaled prices
            + 2 * LOOKAHEAD_WINDOW  # revealed future regional reference load ratios
            + LOOKAHEAD_WINDOW  # revealed future mask
            + 6  # current calendar features
            + 13  # price/capacity/stress/progress context
            + 12  # running household energy/charge distribution + guard costs
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.done = True
        self.episode = None
        self.scenario = None

    def regional_power(self, demand):
        demand = np.asarray(demand, dtype=np.float64)
        return np.array(
            [demand[..., m].sum(axis=-1) for m in self.area_masks], dtype=np.float64
        )

    def _release(self, day):
        start, stop = day * 24, (day + 1) * 24
        self.market_prices[:, start:stop] = self.provider.release_prices(
            self.index, day
        )
        self.reference[start:stop] = self.reference_cache.demand(self.index, day)
        self.known_hours = stop

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "episode_index" in options:
            self.index = int(options["episode_index"])
        else:
            pick = int(self.np_random.integers(len(self.episode_indices)))
            self.index = self.episode_indices[pick]
        self.scenario_index = int(
            options.get(
                "scenario_index", int(self.np_random.integers(len(self.scenarios)))
            )
        )
        self.episode = self.provider.episodes[self.index]
        self.scenario = self.scenarios[self.scenario_index]
        self.capacity = np.asarray(self.scenario.capacity_kw, dtype=np.float64)
        self.history = self.episode.history.copy()
        self.market_prices = np.zeros((2, HORIZON), dtype=np.float64)
        self.reference = np.zeros((HORIZON, self.provider.households), dtype=np.float32)
        self.known_hours = 0
        self._release(0)
        self.hour = 0
        self.energy = np.zeros(self.provider.households, dtype=np.float64)
        self.charge = np.zeros(self.provider.households, dtype=np.float64)
        self.ref_energy = np.zeros(self.provider.households, dtype=np.float64)
        self.ref_charge = np.zeros(self.provider.households, dtype=np.float64)
        self.prev_potential = 0.0
        self.previous_regional = self.episode.previous_prices.copy()
        self.demands = []
        self.prices = []
        self.done = False
        return self._observation(), {}

    def _preceding_demand(self):
        return self.demands[-1] if self.demands else self.episode.demand_history[:, -1]

    def current_market_price(self):
        hour = min(self.hour, HORIZON - 1)
        return float(self.area_weights @ self.market_prices[:, hour])

    def _running_guard_stats(self):
        if self.hour == 0:
            zeros = np.zeros(10, dtype=np.float32)
            return zeros, 0.0, 0.0
        costs = household_costs(
            self.energy,
            self.charge,
            self.ref_energy,
            self.ref_charge,
            self.training_median,
        )
        e_dev = (self.energy - self.ref_energy) / np.maximum(self.ref_energy, 1e-6)
        c_den = np.maximum.reduce(
            (
                np.abs(self.ref_charge),
                0.01 * self.training_median * self.ref_energy,
                np.full_like(self.energy, 1e-6),
            )
        )
        c_inc = (self.charge - self.ref_charge) / c_den
        summary = np.array(
            [
                float(np.clip(e_dev.mean(), -2.0, 2.0)),
                float(np.clip(np.percentile(e_dev, 10), -2.0, 2.0)),
                float(np.clip(np.percentile(e_dev, 50), -2.0, 2.0)),
                float(np.clip(np.percentile(e_dev, 90), -2.0, 2.0)),
                float((np.abs(e_dev) > 0.05).mean()),
                float(np.clip(c_inc.mean(), -2.0, 2.0)),
                float(np.clip(np.percentile(c_inc, 10), -2.0, 2.0)),
                float(np.clip(np.percentile(c_inc, 50), -2.0, 2.0)),
                float(np.clip(np.percentile(c_inc, 90), -2.0, 2.0)),
                float((c_inc > 0.05).mean()),
            ],
            dtype=np.float32,
        )
        return summary, costs["energy"], costs["charge"]

    def _observation(self):
        prep = self.provider.preprocessor
        scales = prep.scales.astype(np.float64)
        # Recent 12h regional load ratios (2, HIST_WINDOW)
        recent_dem = (
            self.history[:, -HIST_WINDOW:, 0].astype(np.float64) * scales[:, None]
        )
        recent_reg_kw = np.stack(
            [recent_dem[m].sum(axis=0) for m in self.area_masks], axis=0
        )
        recent_ratios = (recent_reg_kw / self.capacity[:, None]).astype(np.float32)

        # Recent 12h regional scaled prices & temperatures
        first = np.array([int(np.flatnonzero(m)[0]) for m in self.area_masks])
        recent_prices = self.history[first, -HIST_WINDOW:, 1].astype(np.float32)
        recent_temps = self.history[first, -HIST_WINDOW:, 2].astype(np.float32)
        temp_feats = np.r_[recent_temps[:, -1], recent_temps.mean(axis=1)].astype(
            np.float32
        )

        # Revealed lookahead window (strictly <= known_hours)
        fut_prices = np.zeros((2, LOOKAHEAD_WINDOW), dtype=np.float32)
        fut_ratios = np.zeros((2, LOOKAHEAD_WINDOW), dtype=np.float32)
        fut_mask = np.zeros(LOOKAHEAD_WINDOW, dtype=np.float32)
        avail = max(0, min(self.known_hours - self.hour, LOOKAHEAD_WINDOW))
        if avail > 0:
            sl = slice(self.hour, self.hour + avail)
            fut_prices[:, :avail] = prep.price(self.market_prices[:, sl])
            ref_slice = self.reference[sl].astype(np.float64)
            ref_reg = np.stack(
                [ref_slice[:, m].sum(axis=1) for m in self.area_masks], axis=0
            )
            fut_ratios[:, :avail] = (ref_reg / self.capacity[:, None]).astype(
                np.float32
            )
            fut_mask[:avail] = 1.0

        hour_idx = min(self.hour, HORIZON - 1)
        cal = self.episode.future_calendar[hour_idx].astype(np.float32)
        mkt_p = self.current_market_price()
        prev_p = float(self.area_weights @ self.previous_regional)
        before_ratios = self.regional_power(self._preceding_demand()) / self.capacity
        weights = state_weights(before_ratios) / 5.0
        context = np.array(
            [
                float(prep.price(mkt_p)),
                float(prep.price(prev_p)),
                float((prev_p - mkt_p) / 2.0),
                float(before_ratios[0]),
                float(before_ratios[1]),
                float(weights[0]),
                float(weights[1]),
                float(self.capacity[0] / self.regional_scale[0]),
                float(self.capacity[1] / self.regional_scale[1]),
                float(self.hour / HORIZON),
                float((HORIZON - self.hour) / HORIZON),
                float(max(self.known_hours - self.hour, 0) / 24.0),
                float(self.scenario.quantile),
            ],
            dtype=np.float32,
        )
        guard_summary, e_cost, c_cost = self._running_guard_stats()
        guard_feats = np.r_[guard_summary, np.array([e_cost, c_cost], dtype=np.float32)]
        obs = np.concatenate(
            [
                recent_ratios.ravel(),
                recent_prices.ravel(),
                temp_feats,
                fut_prices.ravel(),
                fut_ratios.ravel(),
                fut_mask,
                cal,
                context,
                guard_feats,
            ]
        ).astype(np.float32)
        require(np.isfinite(obs).all(), "Nonfinite residual observation.")
        return obs

    def action_to_price(self, action):
        val = float(np.asarray(action, dtype=np.float64).ravel()[0])
        val = float(np.clip(val, -1.0, 1.0))
        return float(
            np.clip(
                self.current_market_price() + self.max_delta * val,
                MIN_PRICE,
                MAX_PRICE,
            )
        )

    def market_action(self):
        return np.array([0.0], dtype=np.float32)

    def capacity_rule_price(self):
        price = self.current_market_price()
        predicted = self.engine.predict(
            self.history, price, self.episode.future_calendar[self.hour]
        )
        ratio = self.regional_power(predicted) / self.capacity
        return float(
            np.clip(
                price + max(float(ratio.max()) - 1.0, 0.0) * 1.95,
                MIN_PRICE,
                MAX_PRICE,
            )
        )

    def step_price(self, price):
        require(not self.done, "Episode already finished.")
        price = float(np.clip(price, MIN_PRICE, MAX_PRICE))
        before_ratio = self.regional_power(self._preceding_demand()) / self.capacity
        weights = state_weights(before_ratio)
        step_jump = jump_cost(price, self.previous_regional, self.area_index)
        demand = self.engine.predict(
            self.history, price, self.episode.future_calendar[self.hour]
        )
        ratios = self.regional_power(demand) / self.capacity
        stresses = stress_cost(ratios)
        r_grid = (
            -REWARD_SCALE
            * float(np.sum(weights * stresses))
            / (NORMALIZATION * HORIZON * 2)
        )
        r_jump = -REWARD_SCALE * JUMP_WEIGHT * step_jump / (NORMALIZATION * HORIZON)

        demand_f64 = np.asarray(demand, dtype=np.float64)
        ref_step = self.reference[self.hour].astype(np.float64)
        mkt_step = self.market_prices[self.area_index, self.hour]
        self.energy += demand_f64
        self.charge += demand_f64 * price
        self.ref_energy += ref_step
        self.ref_charge += ref_step * mkt_step

        temp_hour = (
            self.episode.future_temperature[:, self.hour]
            if getattr(self.episode, "future_temperature", None) is not None
            else None
        )
        self.history = append_history(
            self.history,
            demand,
            price,
            self.episode.future_calendar[self.hour],
            self.provider.preprocessor,
            temperature=temp_hour,
        )
        self.demands.append(demand_f64.copy())
        self.prices.append(price)
        self.previous_regional = np.full(2, price)
        self.hour += 1
        self.done = self.hour == HORIZON

        # Exact telescoping potential for cumulative household energy/charge guards.
        guards = household_costs(
            self.energy,
            self.charge,
            self.ref_energy,
            self.ref_charge,
            self.training_median,
        )
        progress = self.hour / float(HORIZON)
        potential = (
            -REWARD_SCALE
            * progress
            * (guards["energy"] + guards["charge"])
            / NORMALIZATION
        )
        r_guard = potential - self.prev_potential
        self.prev_potential = potential
        reward = float(r_grid + r_jump + r_guard)

        if not self.done and self.hour % 24 == 0:
            self._release(self.hour // 24)
        info = {"price": price}
        if self.done:
            info.update(self.result())
        return self._observation(), reward, self.done, False, info

    def step(self, action):
        return self.step_price(self.action_to_price(action))

    def result(self):
        require(self.done, "Complete episode before scoring.")
        return dict(
            origin=self.episode.timestamp,
            scenario=self.scenario.name,
            prices=list(self.prices),
            **score_trajectory(
                self.demands,
                self.prices,
                self.reference,
                self.market_prices,
                self.episode.demand_history[:, -1],
                self.episode.previous_prices,
                self.area_index,
                self.scenario.capacity_kw,
                self.training_median,
            ),
        )


def summarize_rows(rows):
    terms = {
        k: float(np.mean([r["terms"][k] for r in rows])) for k in rows[0]["terms"]
    }
    stats = {
        k: float(np.mean([r["stats"][k] for r in rows])) for k in rows[0]["stats"]
    }
    by_scenario = {}
    for scen in sorted({r["scenario"] for r in rows}):
        sub = [r for r in rows if r["scenario"] == scen]
        by_scenario[scen] = float(np.mean([r["cost"] for r in sub]))
    return dict(
        mean_cost=float(np.mean([r["cost"] for r in rows])),
        cases=len(rows),
        terms=terms,
        stats=stats,
        by_scenario=by_scenario,
        days=rows,
    )


def evaluate_policy(env, policy_fn, indices=None, save_path=None):
    if save_path is not None and Path(save_path).exists():
        return json.loads(Path(save_path).read_text())
    indices = (
        list(indices)
        if indices is not None
        else list(range(len(env.provider.episodes)))
    )
    rows = []
    for index in indices:
        for scenario_index in range(len(env.scenarios)):
            obs, _ = env.reset(
                options={"episode_index": index, "scenario_index": scenario_index}
            )
            while not env.done:
                price_or_action = policy_fn(env, obs)
                if isinstance(price_or_action, float):
                    obs, _, _, _, info = env.step_price(price_or_action)
                else:
                    obs, _, _, _, info = env.step(price_or_action)
            rows.append(env.result())
    summary = summarize_rows(rows)
    if save_path is not None:
        save_json(save_path, summary)
    return summary


def make_ppo(env, seed, ppo_device="cpu"):
    torch.manual_seed(seed)
    np.random.seed(seed)

    def lr_schedule(progress_remaining):
        return 3e-5 + 2.7e-4 * float(progress_remaining)

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=lr_schedule,
        n_steps=HORIZON * 8,
        batch_size=HORIZON,
        n_epochs=6,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.003,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=dict(
            net_arch=dict(pi=[128, 128], vf=[128, 128]),
            activation_fn=torch.nn.Tanh,
            log_std_init=-1.2,
        ),
        seed=seed,
        device=ppo_device,
        verbose=0,
    )
    # Near-zero actor output initialization so step 0 starts right at market baseline.
    with torch.no_grad():
        model.policy.action_net.weight.mul_(0.01)
        model.policy.action_net.bias.zero_()
    return model


def write_plots(output, history, test_results):
    output = Path(output)
    # 1. Learning curve
    if history:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        steps = [r["timesteps"] for r in history]
        axes[0].plot(
            steps, [r["val_cost"] for r in history], "o-", lw=2, label="PPO val"
        )
        if "market_val_cost" in history[0]:
            axes[0].axhline(
                history[0]["market_val_cost"],
                color="#2ca02c",
                ls="--",
                lw=1.8,
                label="Market ({:.4f})".format(history[0]["market_val_cost"]),
            )
        axes[0].set_ylabel("Mean 7-Day Cost (lower=better)")
        axes[0].set_title("Residual PPO Validation Learning Curve")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        for term, col in (
            ("grid", "#d62728"),
            ("charge", "#9467bd"),
            ("energy", "#8c564b"),
            ("jump", "#e377c2"),
        ):
            axes[1].plot(
                steps, [r["terms"][term] for r in history], "o-", color=col, label=term
            )
        axes[1].set_xlabel("Training Timesteps")
        axes[1].set_ylabel("Raw Cost Terms (pre /8)")
        axes[1].legend(ncol=4)
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output / "learning_curve.png", dpi=150)
        plt.close()

    # 2. Test comparison: diurnal pricing + stress response + representative week
    ppo = test_results["ppo"]
    mkt = test_results["market"]
    ppo_prices = np.array([d["prices"] for d in ppo["days"]])
    mkt_prices = np.array([d["prices"] for d in mkt["days"]])
    mkt_ratios = np.array([np.max(d["load_ratios"], axis=1) for d in mkt["days"]])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    hod_ppo = ppo_prices.reshape(-1, EPISODE_DAYS, 24).mean(axis=(0, 1))
    hod_mkt = mkt_prices.reshape(-1, EPISODE_DAYS, 24).mean(axis=(0, 1))
    hod_rat = mkt_ratios.reshape(-1, EPISODE_DAYS, 24).mean(axis=(0, 1))
    axes[0].plot(range(24), hod_mkt, "o-", color="#2ca02c", lw=2, label="Market")
    axes[0].plot(range(24), hod_ppo, "s-", color="#1f77b4", lw=2, label="PPO")
    axes[0].set_xlabel("Hour of Day")
    axes[0].set_ylabel("Mean Price (NOK/kWh)")
    axes[0].set_title("Test Diurnal Pricing vs Grid Load")
    ax2 = axes[0].twinx()
    ax2.plot(range(24), hod_rat, "--", color="#d62728", alpha=0.7, label="Load/Cap")
    ax2.set_ylabel("Load / Capacity", color="#d62728")
    l1, lb1 = axes[0].get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, fontsize=8)
    axes[0].grid(alpha=0.3)

    names = list(test_results.keys())
    costs = [test_results[n]["mean_cost"] for n in names]
    axes[1].bar(names, costs, color=["#1f77b4", "#2ca02c", "#ff7f0e"][: len(names)])
    for i, c in enumerate(costs):
        axes[1].text(i, c, f"{c:.5f}", ha="center", va="bottom", fontsize=9)
    axes[1].set_ylabel("Mean 7-Day Test Cost (lower=better)")
    axes[1].set_title("Test Set Cost Comparison (No Greedy)")
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "test_summary.png", dpi=150)
    plt.close()


def run(
    output=ROOT / "runs/pricing_ppo_v1",
    response_root=ROOT / "runs/response_refinement_v3",
    device="mps",
    ppo_device="cpu",
    seed=42,
    total_timesteps=50400,
    eval_every=8064,
    max_delta=DEFAULT_MAX_DELTA,
    future_temperatures=True,
    skip_test=False,
):
    if device == "mps":
        require(torch.backends.mps.is_available(), "MPS unavailable.")
        require(
            os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "1",
            "Disable MPS fallback explicitly.",
        )
    torch.set_num_threads(4)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache_dir = output / "reference_cache"

    save_json(output / "status.json", dict(stage="loading", pid=os.getpid()))
    data = PreparedData(ROOT / "prepared")
    scenarios = calibrate(data)
    engine = ResponseEngine(data, "new", device, new_root=response_root)

    train_provider = EpisodeProvider(
        data, "train", use_future_temperature=future_temperatures
    )
    val_provider = EpisodeProvider(
        data, "validation", use_future_temperature=future_temperatures
    )
    train_env = ResidualPriceEnv(
        train_provider, engine, scenarios, cache_dir, max_delta=max_delta
    )
    val_env = ResidualPriceEnv(
        val_provider, engine, scenarios, cache_dir, max_delta=max_delta
    )

    # Fast 6-week validation subset during training (spread evenly across January)
    fast_val_indices = np.linspace(
        0, len(val_provider.episodes) - 1, min(6, len(val_provider.episodes)), dtype=int
    ).tolist()

    print(
        f"Loaded {len(train_provider.episodes)} train / {len(val_provider.episodes)} "
        f"val origins | obs_dim={train_env.observation_space.shape[0]} | "
        f"sim={device} | ppo={ppo_device} | steps={total_timesteps}",
        flush=True,
    )

    # Fast market benchmark on the 6-week subset (~30s)
    save_json(output / "status.json", dict(stage="fast_val_market"))
    t0 = time.monotonic()
    market_fast = evaluate_policy(
        val_env, lambda e, o: e.market_action(), indices=fast_val_indices
    )
    print(
        f"Fast val market ({len(fast_val_indices)}w): "
        f"cost={market_fast['mean_cost']:.5f} "
        f"grid={market_fast['terms']['grid']:.4f} ({time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    model = make_ppo(train_env, seed, ppo_device=ppo_device)

    def ppo_policy(e, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action

    history = []
    best_cost = float("inf")
    best_path = output / "best_ppo.zip"
    started = time.monotonic()

    def record_eval(step_count):
        nonlocal best_cost
        ev = evaluate_policy(val_env, ppo_policy, indices=fast_val_indices)
        elapsed = time.monotonic() - started
        entry = dict(
            timesteps=int(step_count),
            seconds=float(elapsed),
            val_cost=ev["mean_cost"],
            market_val_cost=market_fast["mean_cost"],
            terms=ev["terms"],
            by_scenario=ev["by_scenario"],
            overload_hours=ev["stats"]["overload_region_hours"],
            charge_change_nok=ev["stats"]["charge_change_nok"],
        )
        history.append(entry)
        is_best = ev["mean_cost"] < best_cost
        if is_best:
            best_cost = ev["mean_cost"]
            model.save(str(best_path))
        save_json(output / "history.json", history)
        save_json(
            output / "status.json",
            dict(
                stage="training",
                timesteps=int(step_count),
                total_timesteps=int(total_timesteps),
                elapsed_seconds=float(elapsed),
                val_cost=ev["mean_cost"],
                best_val_cost=best_cost,
                market_val_cost=market_fast["mean_cost"],
            ),
        )
        tag = " *BEST*" if is_best else ""
        print(
            f"step={step_count:6d}/{total_timesteps} ({elapsed/60:5.1f}m) | "
            f"val={ev['mean_cost']:.5f} (mkt={market_fast['mean_cost']:.5f}) | "
            f"grid={ev['terms']['grid']:.4f} en={ev['terms']['energy']:.4f} "
            f"chg={ev['terms']['charge']:.4f} jmp={ev['terms']['jump']:.4f}{tag}",
            flush=True,
        )

    class PeriodicEval(BaseCallback):
        def __init__(self, every):
            super().__init__()
            self.every = int(every)
            self.last_eval = 0

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            if self.num_timesteps - self.last_eval >= self.every:
                self.last_eval = self.num_timesteps
                record_eval(self.num_timesteps)

    # Step 0 check (verifies we start right at market!)
    record_eval(0)
    callback = PeriodicEval(eval_every)
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=False,
    )
    if history[-1]["timesteps"] != model.num_timesteps:
        record_eval(model.num_timesteps)

    train_seconds = time.monotonic() - started
    best_model = PPO.load(str(best_path), device=ppo_device)

    def best_policy(e, obs):
        action, _ = best_model.predict(obs, deterministic=True)
        return action

    # Full 24-week validation (PPO vs Market vs Capacity Rule — NO greedy)
    save_json(output / "status.json", dict(stage="full_validation"))
    print("Running full 24-week validation (PPO, Market, Capacity Rule)...", flush=True)
    val_dir = output / "validation"
    val_results = dict(
        ppo=evaluate_policy(val_env, best_policy, save_path=val_dir / "ppo.json"),
        market=evaluate_policy(
            val_env, lambda e, o: e.market_action(), save_path=val_dir / "market.json"
        ),
        capacity_rule=evaluate_policy(
            val_env,
            lambda e, o: e.capacity_rule_price(),
            save_path=val_dir / "capacity_rule.json",
        ),
    )
    for name, res in val_results.items():
        print(
            f"  VAL {name:14s}: cost={res['mean_cost']:.5f} "
            f"grid={res['terms']['grid']:.4f} en={res['terms']['energy']:.4f} "
            f"chg={res['terms']['charge']:.4f} jmp={res['terms']['jump']:.4f}",
            flush=True,
        )

    selection_path = output / "selection.json"
    save_json(
        selection_path,
        dict(
            frozen_before_test=True,
            model="ResidualPPO",
            seed=seed,
            best_checkpoint=str(best_path.resolve()),
            checkpoint_sha256=digest(best_path),
            response_root=str(Path(response_root).resolve()),
            future_temperatures=bool(future_temperatures),
            max_delta=max_delta,
            validation_costs={k: v["mean_cost"] for k, v in val_results.items()},
        ),
    )

    test_results = None
    if not skip_test:
        save_json(output / "status.json", dict(stage="test_evaluation"))
        print("Running full 52-week test evaluation (no greedy)...", flush=True)
        test_provider = EpisodeProvider(
            data,
            "test",
            selection_file=selection_path,
            use_future_temperature=future_temperatures,
        )
        test_env = ResidualPriceEnv(
            test_provider, engine, scenarios, cache_dir, max_delta=max_delta
        )
        test_dir = output / "test"
        test_results = dict(
            ppo=evaluate_policy(test_env, best_policy, save_path=test_dir / "ppo.json"),
            market=evaluate_policy(
                test_env,
                lambda e, o: e.market_action(),
                save_path=test_dir / "market.json",
            ),
            capacity_rule=evaluate_policy(
                test_env,
                lambda e, o: e.capacity_rule_price(),
                save_path=test_dir / "capacity_rule.json",
            ),
        )
        for name, res in test_results.items():
            print(
                f"  TEST {name:13s}: cost={res['mean_cost']:.5f} "
                f"grid={res['terms']['grid']:.4f} en={res['terms']['energy']:.4f} "
                f"chg={res['terms']['charge']:.4f} jmp={res['terms']['jump']:.4f}",
                flush=True,
            )
        write_plots(output, history, test_results)

    summary = dict(
        train_seconds=train_seconds,
        total_seconds=time.monotonic() - started,
        validation={
            k: dict(
                mean_cost=v["mean_cost"],
                terms=v["terms"],
                by_scenario=v["by_scenario"],
            )
            for k, v in val_results.items()
        },
        test=(
            {
                k: dict(
                    mean_cost=v["mean_cost"],
                    terms=v["terms"],
                    by_scenario=v["by_scenario"],
                )
                for k, v in test_results.items()
            }
            if test_results is not None
            else None
        ),
    )
    save_json(output / "summary.json", summary)
    save_json(output / "status.json", dict(stage="complete", **summary))
    print(f"Done in {(time.monotonic() - started)/60:.1f} min -> {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/pricing_ppo_v1")
    parser.add_argument(
        "--response-root", type=Path, default=ROOT / "runs/response_refinement_v3"
    )
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--ppo-device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=50400)
    parser.add_argument("--eval-every", type=int, default=8064)
    parser.add_argument("--max-delta", type=float, default=DEFAULT_MAX_DELTA)
    parser.add_argument("--no-future-temperatures", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()
    run(
        output=args.output,
        response_root=args.response_root,
        device=args.device,
        ppo_device=args.ppo_device,
        seed=args.seed,
        total_timesteps=args.total_timesteps,
        eval_every=args.eval_every,
        max_delta=args.max_delta,
        future_temperatures=not args.no_future_temperatures,
        skip_test=args.skip_test,
    )


if __name__ == "__main__":
    main()
