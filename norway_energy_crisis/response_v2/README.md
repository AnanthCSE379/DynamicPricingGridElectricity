# Consumer simulator refinement (`response_v2`)

The Transformer predicts next-hour household consumption (in kWh) from 24 hours
of normalized demand, log-demand, standardized prices, price steps, regional
ERA5-Land temperatures, cyclic calendar signals and 59 saved household
descriptors. Candidate prices are supplied by the caller.

## Architecture and drift fixes (`response_refinement_v3`)

- **Encoder:** 3 Pre-LayerNorm (`norm_first=True`) Transformer encoder layers,
  `d_model=128`, 4 attention heads (`d_k=32`), feed-forward width `256` (GELU),
  dropout `0.1`, sinusoidal positional encoding, and a 2-layer SiLU residual head
  (**424,321 parameters** per checkpoint). Legacy checkpoints (`d_model=64`,
  2 Post-LN layers) remain loadable automatically via `load_model()`.
- **Mean-reverting persistence head (Config A):** Anchors each prediction to
  `0.95 × prev_load + 0.05 × mean(24h_history)` in inverse-softplus space before
  adding the learned correction, eliminating random-walk upward drift.
- **Single soft saturation ceiling (`SOFT_CAP = 2.0`):** Identity up to `2.0×`
  each household's 95th-percentile load and smoothly bounded above via `tanh`,
  applied once where predictions are produced so outputs and appended histories
  always agree.
- **Live hourly temperatures (`--future-temperatures`):** Multi-day rollouts
  update each hour with actual ERA5-Land regional temperature instead of
  freezing hour-0 temperature.
- **Multi-horizon curriculum & loss:** Trains across horizons
  `1 → 6 → 24 → 48 → 72` hours (`batch_size=192`, `128` at 72h; AdamW
  `weight_decay=3e-4`; 5% warmup + cosine LR `1e-3 → 5e-5`) with:
  `0.5 × MSE_1h + 0.5 × MSE_horizon + 0.25 × energy_bias² + 0.25 × drift_trend²`.

Configuration screening compares **A** (mean-reverting persistence, 717-household
pretraining), **B** (direct head, 717 households), and **C** (direct head, all
1,136 households). Pretraining masks price channels; fine-tuning uses the 717
hourly-spot households. Matched price-free controls (`_no_price`) share the same
architecture and schedule. Optional incumbent comparisons (`--incumbent`) are
skipped automatically when no older `comparison_v1` checkpoints exist.

## Commands

From the repository root:

```sh
make check PYTHON=python
make response-v2-preflight PYTHON=python
make train-response-v2-awake PYTHON=python
```

Direct CLI command (with live ERA5 temperatures and optional fresh output):

```sh
PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -d -i -s -m \
  python3 -u -m norway_energy_crisis.response_v2.train \
  --stage all --device mps --budget-hours 10 \
  --output norway_energy_crisis/runs/response_refinement_v3 \
  --future-temperatures
```

Outputs live under `norway_energy_crisis/runs/response_refinement_v3/`:
`selection.json`, Config A checkpoints (`A_seed{42,7,2026}_{price,no_price}`),
`evaluation.json`, horizon/price/sequence plots and `REPORT.md`.

## Latest Results (`response_refinement_v3`, Config A selected)

- Held-out Feb–Mar `revised_ensemble` (seeds 42 & 7):
  - **24h RMSE:** `0.82956 kWh` (vs. v1 `0.83645` and price-free `0.83364`)
  - **48h RMSE:** `0.85597 kWh`
  - **72h RMSE:** `0.87025 kWh` (72h energy bias `+0.61 kWh/hh`)
- Open-loop 7-day cohort shape correlation vs. recorded smart meters:
  `r = 0.9205` (Jan validation) and `r = 0.8290` (Feb–Mar test), with `+3.6%`
  mean level offset and bounded weather-tracking behavior over 14-day rollouts.

## Simulator API

`ConsumerSimulator(checkpoints, device).forecast(...)` in `model.py` accepts raw
kWh, NOK/kWh, Celsius, local timestamps, household IDs and a supplied price
matrix. Ensembles average predictions before advancing shared histories.
Forecast accuracy and price sensitivity do not establish causal price effects.
