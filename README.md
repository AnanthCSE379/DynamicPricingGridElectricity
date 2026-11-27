# Norwegian electricity pricing research

[![Code checks](https://github.com/AnanthCSE379/DynamicPricingGridElectricity/actions/workflows/ci.yaml/badge.svg)](https://github.com/AnanthCSE379/DynamicPricingGridElectricity/actions/workflows/ci.yaml)

The project models household electricity consumption and learns dynamic hourly
electricity prices using the Norwegian energy-crisis smart-meter dataset.

- Validated hourly readings for 1,136 households; **717 spot-contract households**
  (487 in NO1 Oslo, 230 in NO5 Bergen) form the pricing cohort.
- A frozen **3-layer Pre-LayerNorm Transformer** (`response_refinement_v3`,
  `d_model=128`, 424K parameters) predicts household consumption from 24-hour
  demand/price/ERA5-temperature histories, calendar signals and 59 static
  descriptors, using a mean-reverting persistence anchor (`0.95`), soft ceiling
  (`2.0×`) and 72-hour energy/drift-regularized rollout training.
- The primary pricing controller is a single-model **Continuous Residual PPO**
  agent (`pricing_v2/train_ppo.py`) trained on **7-day (168-hour) episodes**
  with a compact 143-dim regional/fairness state, exact telescoping hourly
  reward shaping and smooth residual adjustments (`±0.65 NOK/kWh`) around
  Nord Pool day-ahead market prices.
- Its objective balances regional grid stress (adaptive pre-action weight
  `1 → 5`), `±5%` household energy stability, `+5%` household bill protection
  and quadratic hourly price-jump smoothness.
- On held-out Feb–Mar 2022 evaluation (52 seven-day weeks × 3 capacity
  scenarios), Residual PPO beats market pricing on **52/52 weeks (−3.51% cost)**
  and beats the rule-based capacity controller by **16.92%**, while producing
  **6% smoother** hourly prices than the raw spot market.
- A Jupyter inspection notebook (`norway_energy_crisis/modeltesting.ipynb`)
  renders 14-day (336-hour) demand, pricing and drift checks, and a Streamlit
  dashboard visualizes training and household trajectories.

Pricing models consumption without physical allocation or forced consumption
floors. All counterfactual price responses are model predictions; they do not
establish causal consumer response or actual electrical-grid stability.

## Organisation

| Location | Purpose |
| --- | --- |
| [Data pipeline](norway_energy_crisis/README.md) | Cleaning, preprocessing, ERA5 alignment and original consumer models |
| [response_v2/](norway_energy_crisis/response_v2/README.md) | Upgraded 72h drift-fixed Transformer consumer simulator and evaluation |
| [pricing_v2/](norway_energy_crisis/pricing_v2/README.md) | 7-day Residual PPO pricing trainer (`train_ppo.py`), reward accounting and legacy DQN harness |
| [modeltesting.ipynb](norway_energy_crisis/modeltesting.ipynb) | 14-day (336h) PPO vs. Market vs. Recorded demand and pricing notebook |
| [inspection/](norway_energy_crisis/inspection/README.md) | Streamlit training and household episode dashboard |
| [capacity/](norway_energy_crisis/capacity/README.md) | Earlier regional allocation experiments |
| [dqn/](norway_energy_crisis/dqn/README.md) | Earlier pricing study and shared simulation/training utilities |

Shared utilities retain their original module paths so frozen experiment
fingerprints and checkpoint loading remain valid.

## Commands

Run from the repository root using your Python environment:

```sh
make install-dev PYTHON=python
make check PYTHON=python
make install-dashboard PYTHON=python
make dashboard PYTHON=python
make ppo-status PYTHON=python
```

### Consumer simulator (Transformer)

```sh
make response-v2-preflight PYTHON=python
make train-response-v2-awake PYTHON=python BUDGET_HOURS=10
make evaluate-response-v2 PYTHON=python
```

### Primary 7-day Residual PPO pricing controller

```sh
make train-ppo-awake PYTHON=python
make ppo-status PYTHON=python
```

Training uses MPS for the 717-household Transformer simulator (with
`PYTORCH_ENABLE_MPS_FALLBACK=0` and `caffeinate -d -i -s -m`), runs the compact
PPO policy on CPU, skips slow greedy/constant brute-force baselines, and
evaluates directly against `market` and `capacity_rule` on both 24 validation
weeks and 52 held-out test weeks. Use `make help` for all targets (including
legacy multi-seed DQN targets). See the
[pricing guide](norway_energy_crisis/pricing_v2/README.md) for full details.

Raw downloads, prepared arrays, weather caches, papers and `runs/` stay local
and are ignored by Git. Consumer checkpoints and prepared data are required for
real-data inference/training; cloning the code does not download them.

GitHub Actions runs formatting (`black`), lint (`ruff`), Makefile/CLI entry
checks and every discovered fixture test using Python 3.13 with pandas 2 and
pandas 3 on CPU. Optional dashboard tests run in the pandas 2 job. Fixture tests
synthesize their own data, weather and checkpoints and require no private files.
