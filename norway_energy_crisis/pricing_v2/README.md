# Dynamic pricing (`pricing_v2`)

This package trains and evaluates hourly dynamic electricity pricing policies
over **7-day (168-hour) episodes** across **717 Norwegian spot-contract
households** (487 in NO1 Oslo, 230 in NO5 Bergen) using the frozen upgraded
Transformer simulator (`runs/response_refinement_v3`).

- **Primary trainer (`train_ppo.py`):** Single-model **Continuous Residual PPO**
  with compact 143-dim regional/fairness state, exact telescoping hourly reward
  shaping, continuous adjustments (`±0.65 NOK/kWh`) around Nord Pool day-ahead
  prices, and direct evaluation against `market` and `capacity_rule` (no slow
  `greedy` or brute-force constant enumeration).
- **Legacy harness (`train.py`):** Multi-seed discrete DQN comparison (retained
  for reference and fixture test compatibility; supports `new`-only mode when
  v1 checkpoints are absent).

No physical allocation, consumption floor, backlog or consumer retraining is
used. Regional limits use training-set 95th (`mild`), 90th (`moderate`) and
75th (`severe`) historical load percentiles.

## 7-Day Multi-Objective Reward (`objective.py`)

For `B(x) = (x / (1 + x))²` over `HORIZON = 168` hours (`EPISODE_DAYS = 7`):

```text
g(z) = 0.5 × [B(max(z − 0.90, 0) / 0.10) + B(max(z − 1.00, 0) / 0.10)]
u    = clip((preceding_load_ratio − 0.80) / 0.20, 0, 1)
w    = 1 + 4 × u² × (3 − 2u)       # 1 at ≤80%, 3 at 90%, 5 at ≥100%
jump = mean_households(min(|p_t − p_{t−1}| / 1.95, 1)²)
```

- **Grid stress (`grid`):** Hourly weighted regional stress `mean(w × g)`.
- **Household energy (`energy`):** Two-sided `B` penalty for household 7-day
  energy deviation beyond `±5%` relative to the market-price reference rollout.
- **Household bill (`charge`):** One-sided `B` penalty for household 7-day
  spot-energy charge increase beyond `+5%` (savings receive zero bonus).
- **Price smoothness (`jump`):** Strictly convex quadratic penalty on hourly
  price changes (`JUMP_RANGE = 1.95 NOK/kWh`, `JUMP_WEIGHT = 1.0`, no
  switch-count penalty).
- **Total cost & reward:**
  `cost = (grid + energy + charge + jump) / 8.0 ∈ [0, 1]`,
  `EpisodeReward = −100 × cost`.

In `ResidualPriceEnv` (`train_ppo.py`), the cumulative `energy` and `charge`
guards are delivered smoothly at every hour via exact telescoping potential
shaping:
`Φ_t = −(100 / 8) × ((t + 1) / 168) × (energy_t + charge_t)`,
`r_guard_t = Φ_t − Φ_{t−1}`.
Summing all 168 hourly rewards reproduces `−100 × score_trajectory()["cost"]`
to floating-point precision (`< 1e-12`) while eliminating the hour-167 sparse
reward cliff.

## Residual PPO Architecture (`train_ppo.py`)

- **Compact 143-dim observation:**
  - Recent 12h regional load/capacity ratios (`24`), scaled prices (`24`), and
    current + 12h-mean regional temperatures (`4`).
  - Revealed day-ahead 12h lookahead: Nord Pool market prices (`24`), baseline
    market-price regional load/capacity forecast (`24`), and validity mask
    (`12`, strictly zeroed beyond the current revealed day).
  - Calendar (`6`) + current price/stress/capacity/progress context (`13`).
  - Running household energy/bill deviation quantiles (`mean, p10, p50, p90`,
    fraction `> 5%`) and current guard costs (`12`).
- **Continuous residual action:** `a ∈ [−1, 1]` mapped to
  `clip(market_price + 0.65 × a, 0.05, 2.00)`. The policy output head is scaled
  near zero at initialization so step 0 starts at the `market` baseline.
- **PPO settings:** `[128, 128]` Tanh Actor & Critic (`~35K` params, CPU),
  frozen Transformer simulator on `mps`, `n_steps=1344` (8 episodes/update),
  `batch_size=168`, `n_epochs=6`, `gamma=0.99`, `gae_lambda=0.95`,
  `clip_range=0.2`, `ent_coef=0.003`, linear LR `3e-4 → 3e-5`, `50,400`
  timesteps (`300` seven-day episodes), single model (`seed=42`).

## Commands

From the repository root:

```sh
make check PYTHON=python
make train-ppo-awake PYTHON=python
make ppo-status PYTHON=python
```

Direct CLI command:

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -d -i -s -m \
  python3 -u -m norway_energy_crisis.pricing_v2.train_ppo \
  --response-root norway_energy_crisis/runs/response_refinement_v3 \
  --output norway_energy_crisis/runs/pricing_ppo_v1
```

Outputs live in `norway_energy_crisis/runs/pricing_ppo_v1/`:
`best_ppo.zip`, `history.json`, `selection.json`, `validation/{ppo,market,capacity_rule}.json`,
`test/{ppo,market,capacity_rule}.json`, `summary.json`, `learning_curve.png`
and `test_summary.png`.

## Latest Results (`pricing_ppo_v1`)

| Split | Policy | Mean 7-Day Cost | vs. Market | `grid` | `charge` | `jump` | Weeks Won |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Val (24w Jan) | **Residual PPO** | **`0.03752`** | **−3.37%** | **`0.2989`** | `0.0000` | **`0.00123`** | **24 / 24** |
| Val (24w Jan) | Market | `0.03883` | — | `0.3094` | `0.0000` | `0.00123` | — |
| Val (24w Jan) | Capacity Rule | `0.04256` | +9.61% | `0.2993` | `0.0397` | `0.00141` | — |
| Test (52w Feb–Mar) | **Residual PPO** | **`0.01533`** | **−3.51%** | **`0.1218`** | `0.0001` | **`0.00058`** | **52 / 52** |
| Test (52w Feb–Mar) | Market | `0.01589` | — | `0.1261` | `0.0001` | `0.00062` | — |
| Test (52w Feb–Mar) | Capacity Rule | `0.01846` | +16.14% | `0.1233` | `0.0233` | `0.00072` | — |

On 14-day continuous diagnostic rollouts (`modeltesting.ipynb`, `severe`
capacity across `2022-01-02`, `2022-01-16`, `2022-02-05`), PPO shaves
**931–1,430 kWh** of grid overload per 14-day window while staying within
`+0.016` to `+0.027 NOK/kWh` of average market prices.

Results remain model-based retrospective evaluations under frozen simulator
dynamics; they do not establish causal consumer elasticity or physical feeder
stability.
