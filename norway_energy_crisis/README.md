# Norwegian data and models

The active workflow is **data → frozen drift-fixed Transformer (`response_v2`)
→ 7-day Residual PPO pricing (`pricing_v2/train_ppo.py`) → 14-day notebook and
dashboard inspection**.

## Data pipeline

- `clean_data.py` validates the six raw CSVs, household/hour keys and survey
  codes; joins prices by region, date and hour; and records source hashes.
- Demand stays in kWh per one-hour interval. Price converts precisely from
  NOK/MWh to NOK/kWh. Genuine zero demand and negative prices are preserved.
- Regional ERA5-Land temperature is cached and aligned to the dataset's 24-hour
  day convention. It is a regional proxy, not household measurement.
- `preprocess.py` fits scales and category encodings on training data only and
  saves the inference contract. It preserves unknown survey answers explicitly.
- The primary cohort contains 717 spot-contract households: 487 in NO1 (Oslo)
  and 230 in NO5 (Bergen). The full cleaned panel retains all 1,136 households.

Training ends December 2021; January 2022 is validation; February–March 2022 is
held-out follow-up evaluation. History and target windows stay within each
partition. Multi-day rollouts support live hourly ERA5 regional temperatures via
`--future-temperatures` (default enabled in `train_ppo.py` and Makefile
targets); future measured demand never enters inference or policy observations.

Initial data preparation, when outputs do not already exist:

```sh
make clean-data PYTHON=python
make preprocess PYTHON=python
```

Raw CSVs remain in this directory to preserve existing provenance paths.
`cleaned/`, `prepared/`, `weather_cache/` and `runs/` are local ignored folders.

## Models and inspection

| Component | What it contains |
| --- | --- |
| `train_response.py` | Original RNN/GRU/LSTM/Transformer comparison and checkpoint loading |
| [response_v2/](response_v2/README.md) | Upgraded 3-layer Pre-LN Transformer (`d_model=128`), 72h curriculum, mean-reverting anchor, drift/energy loss and evaluation |
| [pricing_v2/](pricing_v2/README.md) | Primary 7-day single-model Residual PPO (`train_ppo.py`), 7-day shared reward accounting and legacy multi-seed DQN harness (`train.py`) |
| [modeltesting.ipynb](modeltesting.ipynb) | Interactive 14-day (336h) rollout comparison of PPO, Market-sim and Recorded demand/prices |
| [inspection/](inspection/README.md) | Streamlit viewer for rewards, actions, household traces and diagnostics |
| [capacity/](capacity/README.md) | Separate regional allocation study and tested allocators |
| [dqn/](dqn/README.md) | Original pricing comparison and shared utilities used by later experiments |

Current pricing has no allocation, consumption floor or recovery queue. Capacity
limits are declared stress-test assumptions (95th/90th/75th percentiles).
Spot-energy charges are accounting proxies, not complete retail bills or
measured welfare.

```sh
make check PYTHON=python
make train-response-v2-awake PYTHON=python
make train-ppo-awake PYTHON=python
make ppo-status PYTHON=python
make dashboard PYTHON=python
```

## Results and reproducibility

- Latest trained Transformer: `runs/response_refinement_v3/` (Config A selected;
  held-out 24h RMSE `0.82956`, 48h `0.85597`, 72h `0.87025`, 7-day cohort shape
  correlation `r = 0.92` in Jan and `r = 0.83` in Feb–Mar with `+3.6%` mean
  offset).
- Latest Residual PPO pricing run: `runs/pricing_ppo_v1/` (`best_ppo.zip`,
  `summary.json`, `learning_curve.png`, `test_summary.png`; wins **24/24**
  validation weeks `−3.37%` and **52/52** test weeks `−3.51%` vs. Market,
  **−16.92%** vs. `capacity_rule`, 6% smoother hourly prices).
- The [pipeline report](docs/pipeline_report.md) summarizes historical
  benchmarks alongside the latest `response_refinement_v3` and `pricing_ppo_v1`
  milestones.

Forecast improvements and simulator optimization do not establish causal demand
response. Previously examined dates remain retrospective evidence.
