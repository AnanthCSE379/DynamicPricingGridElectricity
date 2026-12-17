"""Glass-box Polynomial Regression consumer surrogate on the Transformer's inputs.

Fits Degree-1 (linear), Degree-2 (quadratic + pairwise interactions), and
Degree-2 + Cubic (temperature/price/load cubic terms) polynomial models using
the exact same `(history, static, price, target_calendar)` inputs, splits, and
72-hour rollout evaluation as `response_refinement_v3`.
"""

import argparse
from itertools import combinations_with_replacement
import json
from pathlib import Path
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from norway_energy_crisis.clean_data import require, save_json
from norway_energy_crisis.response_v2.data import ConsumerData, FEATURES, TransitionSampler, origins_for
from norway_energy_crisis.response_v2.evaluate import actuals, forecast, price_curves, summarize
from norway_energy_crisis.response_v2.model import SOFT_CAP, rollout


CORE_NAMES = [
    "demand_t1",
    "demand_t2",
    "demand_t3",
    "demand_t24",
    "demand_mean24",
    "demand_mean6",
    "demand_log1p",
    "temp",
    "temp_mean24",
    "temp_diff24",
    "next_price",
    "price_change",
    "price_mean24",
    "cal_noon",
    "cal_sin_hr",
    "cal_wd_sin",
    "cal_wd_cos",
    "cal_yr_sin",
    "cal_yr_cos",
]

CUBIC_INDICES = (0, 3, 7, 10, 11)  # demand_t1, demand_t24, temp, next_price, price_change


def extract_core_features(history, price, target_calendar, price_enabled=True):
    """Extract 19 named physical/temporal features from the Transformer inputs."""
    require(history.shape[1:] == (24, len(FEATURES)), "History feature shape.")
    change = price - history[:, -1, 1]
    p_mean = history[:, :, 1].mean(-1)
    if not price_enabled:
        price = torch.zeros_like(price)
        change = torch.zeros_like(change)
        p_mean = torch.zeros_like(p_mean)
    return torch.stack(
        [
            history[:, -1, 0],
            history[:, -2, 0],
            history[:, -3, 0],
            history[:, 0, 0],
            history[:, :, 0].mean(-1),
            history[:, -6:, 0].mean(-1),
            history[:, -1, 9],
            history[:, -1, 2],
            history[:, :, 2].mean(-1),
            history[:, -1, 2] - history[:, 0, 2],
            price,
            change,
            p_mean,
            target_calendar[:, 0],
            target_calendar[:, 1],
            target_calendar[:, 2],
            target_calendar[:, 3],
            target_calendar[:, 4],
            target_calendar[:, 5],
        ],
        dim=-1,
    )


def build_poly_spec(degree=2, include_cubic=True):
    """Return (feature_names, pair_i, pair_j, cubic_idx) for polynomial expansion."""
    names = list(CORE_NAMES)
    pair_i, pair_j = [], []
    if degree >= 2:
        for i, j in combinations_with_replacement(range(len(CORE_NAMES)), 2):
            pair_i.append(i)
            pair_j.append(j)
            names.append(f"{CORE_NAMES[i]}^2" if i == j else f"{CORE_NAMES[i]}*{CORE_NAMES[j]}")
    cubic_idx = []
    if include_cubic and degree >= 2:
        for idx in CUBIC_INDICES:
            cubic_idx.append(idx)
            names.append(f"{CORE_NAMES[idx]}^3")
    return names, pair_i, pair_j, cubic_idx


class PolynomialConsumerModel(nn.Module):
    """Drop-in glass-box polynomial regression compatible with `rollout()`."""

    def __init__(self, static_size, degree=2, include_cubic=True, use_price=True):
        super().__init__()
        self.degree = int(degree)
        self.include_cubic = bool(include_cubic)
        self.use_price = bool(use_price)
        self.static_size = int(static_size)
        poly_names, pair_i, pair_j, cubic_idx = build_poly_spec(degree, include_cubic)
        self.poly_names = poly_names
        self.all_names = poly_names + [f"static_{k}" for k in range(static_size)]
        self.register_buffer("pair_i", torch.tensor(pair_i, dtype=torch.long))
        self.register_buffer("pair_j", torch.tensor(pair_j, dtype=torch.long))
        self.register_buffer("cubic_idx", torch.tensor(cubic_idx, dtype=torch.long))
        n_poly = len(poly_names)
        self.register_buffer("poly_mean", torch.zeros(n_poly))
        self.register_buffer("poly_std", torch.ones(n_poly))
        self.linear = nn.Linear(n_poly + static_size, 1)

    def expand(self, history, static, price, target_calendar, price_enabled=True):
        enabled = self.use_price and price_enabled
        core = extract_core_features(history, price, target_calendar, enabled)
        parts = [core]
        if self.pair_i.numel() > 0:
            parts.append(core[:, self.pair_i] * core[:, self.pair_j])
        if self.cubic_idx.numel() > 0:
            parts.append(core[:, self.cubic_idx] ** 3)
        poly = torch.cat(parts, dim=-1)
        poly_norm = (poly - self.poly_mean) / self.poly_std.clamp_min(1e-6)
        return torch.cat([poly_norm, static], dim=-1)

    def encode(self, history, price_enabled=True):
        return history

    def predict_encoded(
        self, encoded, history, static, price, target_calendar, price_enabled=True
    ):
        return self.forward(history, static, price, target_calendar, price_enabled)

    def forward(self, history, static, price, target_calendar, price_enabled=True):
        feats = self.expand(history, static, price, target_calendar, price_enabled)
        return F.softplus(self.linear(feats)[:, 0])


def fit_ridge_init(model, data, n_samples=120000, ridge_alpha=100.0, device="cpu"):
    """Compute feature standardization and closed-form Ridge weights on 1h targets."""
    sampler = TransitionSampler(data, data.primary, seed=42)
    h, t, _ = sampler.sample(n_samples)
    inputs = data.inputs(h, t, 1, future_temperatures=True).to(device)
    target = data.targets(h, t, 1).to(device)
    with torch.no_grad():
        core = extract_core_features(
            inputs.history, inputs.prices[:, 0], inputs.calendar[:, 0], model.use_price
        )
        parts = [core]
        if model.pair_i.numel() > 0:
            parts.append(core[:, model.pair_i] * core[:, model.pair_j])
        if model.cubic_idx.numel() > 0:
            parts.append(core[:, model.cubic_idx] ** 3)
        poly = torch.cat(parts, dim=-1)
        mean = poly.mean(dim=0)
        std = poly.std(dim=0).clamp_min(1e-3)
        model.poly_mean.copy_(mean)
        model.poly_std.copy_(std)
        X = torch.cat([(poly - mean) / std, inputs.static], dim=-1)
        X_aug = torch.cat([X, torch.ones((X.shape[0], 1), device=device)], dim=-1)
        # Inverse softplus target so softplus(X @ w) matches scaled demand
        y_scaled = (target[:, 0] / inputs.scales).clamp_min(1e-4)
        y_logit = y_scaled + torch.log(-torch.expm1(-y_scaled))
        XtX = X_aug.T @ X_aug
        reg = torch.eye(XtX.shape[0], device=device) * ridge_alpha
        reg[-1, -1] = 0.0  # do not regularize intercept
        w = torch.linalg.solve(XtX + reg, X_aug.T @ y_logit)
        model.linear.weight.data.copy_(w[:-1].unsqueeze(0))
        model.linear.bias.data.copy_(w[-1:].clone())


def finetune_rollout(model, data, steps=900, batch_size=256, device="cpu"):
    """Fine-tune polynomial weights on multi-step rollout loss (1h -> 6h -> 24h -> 48h)."""
    model.train()
    sampler = TransitionSampler(data, data.primary, seed=7)
    train_mean = float(
        np.mean(data.demand[data.primary[:, None], np.flatnonzero(data.partitions == 0)])
    )
    loss_scale = max(train_mean**2, 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    for step in range(1, steps + 1):
        frac = step / steps
        horizon = 1 if frac < 0.15 else (6 if frac < 0.35 else (24 if frac < 0.65 else 48))
        h, t, w = sampler.sample(batch_size)
        inputs = data.inputs(h, t, horizon, future_temperatures=True).to(device)
        target = data.targets(h, t, horizon).to(device)
        w = w.to(device)[:, None]
        pred = rollout(model, inputs, horizon)
        pointwise = torch.mean(w * (pred - target) ** 2)
        energy_bias_sq = torch.mean(w[:, 0] * (pred.mean(1) - target.mean(1)) ** 2)
        if horizon >= 6:
            k = max(1, horizon // 4)
            pt = pred[:, -k:].mean(1) - pred[:, :k].mean(1)
            tt = target[:, -k:].mean(1) - target[:, :k].mean(1)
            drift_sq = torch.mean(w[:, 0] * (pt - tt) ** 2)
        else:
            drift_sq = torch.tensor(0.0, device=device)
        loss = (pointwise + 0.25 * energy_bias_sq + 0.25 * drift_sq) / loss_scale
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
    model.eval()


def inspect_coefficients(model, top_k=35):
    """Return sorted coefficients and grouped physics breakdown."""
    weights = model.linear.weight.detach().cpu().numpy().ravel()
    bias = float(model.linear.bias.detach().cpu().item())
    names = model.all_names
    pairs = sorted(zip(names, weights), key=lambda x: abs(x[1]), reverse=True)

    # Specifically extract temperature & price terms
    temp_terms = [(n, float(w)) for n, w in pairs if "temp" in n]
    price_terms = [(n, float(w)) for n, w in pairs if "price" in n]
    demand_terms = [(n, float(w)) for n, w in pairs if "demand" in n][:15]
    cal_terms = [(n, float(w)) for n, w in pairs if "cal_" in n][:15]
    return {
        "bias": bias,
        "num_params": int(len(weights) + 1),
        "top_terms": [(n, float(w)) for n, w in pairs[:top_k]],
        "temperature_terms": temp_terms[:20],
        "price_terms": price_terms[:20],
        "demand_terms": demand_terms,
        "calendar_terms": cal_terms,
    }


def make_plots(output, test_results, transformer_eval, poly_model, data):
    """Plot RMSE by horizon vs Transformer and Temperature/Price learned curves."""
    output = Path(output)
    # 1. Horizon RMSE comparison
    fig, ax = plt.subplots(figsize=(9, 4.8))
    hrs = np.arange(1, 73)
    if "revised_ensemble" in transformer_eval.get("test", {}):
        ax.plot(
            hrs,
            transformer_eval["test"]["revised_ensemble"]["rmse_by_horizon"],
            lw=2.5,
            color="#1f77b4",
            label=f"Transformer Ensemble (24h={transformer_eval['test']['revised_ensemble']['rmse_24h']:.3f})",
        )
    if "previous_day" in transformer_eval.get("test", {}):
        ax.plot(
            hrs,
            transformer_eval["test"]["previous_day"]["rmse_by_horizon"],
            lw=1.8,
            ls="--",
            color="#7f7f7f",
            label=f"Previous Day (24h={transformer_eval['test']['previous_day']['rmse_24h']:.3f})",
        )
    colors = {"linear": "#ff7f0e", "poly_deg2": "#2ca02c", "poly_deg2_cubic": "#d62728"}
    for name, res in test_results.items():
        ax.plot(
            hrs,
            res["rmse_by_horizon"],
            lw=2.0,
            color=colors.get(name, "#9467bd"),
            label=f"{name} (24h={res['rmse_24h']:.3f}, 72h={res['rmse_72h']:.3f})",
        )
    ax.set_xlabel("Forecast Horizon (hours)")
    ax.set_ylabel("Test RMSE (kWh)")
    ax.set_title("Glass-Box Polynomial Regression vs. 3-Layer Transformer (717 Households)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "poly_vs_transformer_rmse.png", dpi=160)
    plt.close(fig)

    # 2. Temperature response curve & Top Coefficients
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    # Left: Top 18 non-static standardized coefficients
    coef_info = inspect_coefficients(poly_model, top_k=50)
    non_static = [(n, w) for n, w in coef_info["top_terms"] if not n.startswith("static_")][:18]
    non_static = list(reversed(non_static))
    labels = [n for n, _ in non_static]
    vals = [w for _, w in non_static]
    bar_cols = ["#d62728" if "temp" in n else ("#2ca02c" if "price" in n else "#1f77b4") for n in labels]
    axes[0].barh(labels, vals, color=bar_cols, alpha=0.85)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_xlabel("Standardized Logit Coefficient (effect per 1 SD)")
    axes[0].set_title("Top Learned Polynomial Terms (Red=Temp, Green=Price, Blue=Load/Cal)")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Marginal Temperature & Price Curves (holding other features at sample mean)
    t_mean = float(data.state["temperature_mean"])
    t_std = float(data.state["temperature_std"])
    temps_c = np.linspace(-20.0, 20.0, 81)
    temps_z = (temps_c - t_mean) / t_std
    # Evaluate 1-step average prediction across a validation batch when varying temp
    val_origins = origins_for(data.partitions, 1, 1, daily=True)[:10]
    hh = data.primary[:100]
    batch = data.inputs(hh, np.repeat(val_origins[0], len(hh)), 1, future_temperatures=True)
    base_hist = batch.history.clone()
    preds_c = []
    with torch.no_grad():
        for tz in temps_z:
            h_mod = base_hist.clone()
            h_mod[:, -1, 2] = float(tz)
            h_mod[:, :, 2] = float(tz)  # steady temperature level
            p = poly_model(
                h_mod,
                batch.static,
                batch.prices[:, 0],
                batch.calendar[:, 0],
            )
            preds_c.append(float((p * batch.scales).mean()))
    axes[1].plot(temps_c, preds_c, lw=2.5, color="#d62728", label="Polynomial Surrogate")
    axes[1].set_xlabel("Outdoor Temperature (°C)")
    axes[1].set_ylabel("Mean Predicted Load (kWh)")
    axes[1].set_title("Learned Temperature-Demand Curve (Linear vs. Quadratic/Cubic)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output / "poly_interpretability.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cleaned", default="norway_energy_crisis/cleaned")
    parser.add_argument("--data", default="norway_energy_crisis/prepared")
    parser.add_argument(
        "--prepared-v2", default="norway_energy_crisis/runs/response_refinement_v3/prepared"
    )
    parser.add_argument(
        "--transformer-eval",
        default="norway_energy_crisis/runs/response_refinement_v3/evaluation.json",
    )
    parser.add_argument("--output", default="norway_energy_crisis/runs/poly_surrogate_v1")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    t0 = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    data = ConsumerData(args.cleaned, args.data, args.prepared_v2)
    test_days = origins_for(data.partitions, 2, 72, daily=True)
    truth = actuals(data, test_days, 72)

    configs = [
        ("linear", 1, False),
        ("poly_deg2", 2, False),
        ("poly_deg2_cubic", 2, True),
    ]
    test_results = {}
    trained_models = {}

    for name, degree, inc_cubic in configs:
        print(f"Training {name} (degree={degree}, cubic={inc_cubic})...", flush=True)
        model = PolynomialConsumerModel(
            data.features.static.shape[1], degree=degree, include_cubic=inc_cubic
        ).to(args.device)
        fit_ridge_init(model, data, n_samples=150000, ridge_alpha=100.0, device=args.device)
        finetune_rollout(model, data, steps=900, batch_size=256, device=args.device)
        pred = forecast(
            [model], data, test_days, 72, args.device, batch_size=256, future_temperatures=True, soft_cap=SOFT_CAP
        )
        summary = summarize(pred, truth, data, test_days)
        curves = price_curves([model], data, origins_for(data.partitions, 2, 1, daily=True)[:10], args.device)
        summary["price_curves_summary"] = {
            k: curves[k]
            for k in ("flat_response_fraction", "household_relative_span_quantiles")
            if k in curves
        }
        summary["coefficients"] = inspect_coefficients(model, top_k=40)
        test_results[name] = summary
        trained_models[name] = model
        print(
            f"  {name}: params={summary['coefficients']['num_params']}, "
            f"1h={summary['rmse_1h']:.5f}, 24h={summary['rmse_24h']:.5f}, "
            f"48h={summary['rmse_48h']:.5f}, 72h={summary['rmse_72h']:.5f}, "
            f"bias={summary['energy_bias_kwh_per_household']:+.4f}",
            flush=True,
        )

    transformer_eval = {}
    if Path(args.transformer_eval).exists():
        transformer_eval = json.loads(Path(args.transformer_eval).read_text())

    save_json(output / "poly_evaluation.json", test_results)
    make_plots(
        output, test_results, transformer_eval, trained_models["poly_deg2_cubic"], data
    )
    print(f"Done in {time.monotonic() - t0:.1f}s -> {output}", flush=True)


if __name__ == "__main__":
    main()
