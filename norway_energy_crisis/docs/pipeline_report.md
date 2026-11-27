# Norwegian pipeline: completed work

## 1. Data cleaning and preprocessing

Cleaning validated all 14,913,408 hourly observations for 1,136 households. There are no missing hours, conflicting household/hour records, missing consumption values or negative consumption. All 1,469 genuine zeros were retained. Raw files were preserved and their hashes recorded.

The primary cohort has 717 hourly spot-contract households: 487 in Oslo/NO1 and 230 in Bergen/NO5. Regional prices preserve negative values and use the precise NOK/MWh divided by 1,000 conversion. ERA5-Land temperature was cached and aligned to the panel's 24-hour-day convention; no unresolved weather gaps remain.

Training-only preprocessing is complete. Five- and 24-hour histories share 10,921 eligible training origins, 30 validation days and 58 held-out test days. Every history and complete 24-hour target stays within its chronological partition. Calendar encoding, household descriptors and normalization are saved for inference.

## 2. Historical benchmarks (v1 response & 48h DQN)

The initial response comparison selected a 2-layer 24-hour Transformer achieving mean test RMSE 0.83645 kWh (vs. 0.84228 price-free and 1.11073 previous-day demand). When rolled out over 7–14 days, however, pure persistence anchoring and frozen origin temperatures produced monotonic upward load drift.

An initial 48-hour DQN experiment (`dqn_v1`) completed six MPS fits and 1,204,632 decisions comparing 2.00 and 3.00 NOK/kWh caps; neither the wider cap nor discrete switching outperformed projected market pricing. Extending the discrete 22k-dim DQN directly to 7-day episodes (`pricing_7d_v1`, now removed) also failed to beat market pricing (`0/24` validation weeks) due to replay-buffer collapse (`buffer_size=3000`), high-dimensional overfitting (`5.7M` parameters), sparse terminal penalties at hour 167 and large discrete price jumps.

## 3. Upgraded consumer simulator (`response_refinement_v3`)

To resolve multi-day drift, `response_v2` was upgraded to a 3-layer Pre-LayerNorm Transformer (`d_model=128`, 4 heads, `dim_feedforward=256`, 424,321 parameters) with a mean-reverting persistence anchor (`persistence_decay=0.95`), a single soft saturation ceiling (`SOFT_CAP=2.0`), live hourly ERA5 temperatures (`--future-temperatures`), and 72-hour curriculum rollout training regularized with energy-balance (`0.25`) and drift-trend (`0.25`) penalties.

Config A was selected cleanly (~6.96h MPS run). On held-out Feb–Mar test windows, the 2-seed `revised_ensemble` achieved:
- 24h RMSE: **0.82956 kWh** (improving on v1 `0.83645` and price-free `0.83364`)
- 48h RMSE: **0.85597 kWh**; 72h RMSE: **0.87025 kWh** (72h energy bias `+0.61 kWh/hh`)
- Open-loop 7-day cohort shape correlation vs. recorded smart meters: **`r = 0.9205`** (Jan validation) and **`r = 0.8290`** (Feb–Mar test), with a `+3.6%` mean baseline offset and bounded weather-tracking dynamics over 14-day rollouts.

## 4. 7-day Continuous Residual PPO pricing (`pricing_ppo_v1`)

Replacing discrete DQN with a single-model **Continuous Residual PPO** agent (`pricing_v2/train_ppo.py`) — compact 143-dim state (`~35K` parameters), continuous residual price `±0.65 NOK/kWh` around Nord Pool day-ahead prices, exact telescoping hourly shaping for the `±5%` energy and `+5%` bill guards, quadratic jump smoothness penalty, and `gamma=0.99 / gae_lambda=0.95` — resolved the 7-day control failure (~55 min training, ~2h 14m including full val/test evaluation with no greedy overhead):

- **Validation (24 Jan weeks × 3 scenarios):** PPO mean cost **`0.03752`** vs. Market `0.03883` (**−3.37%**, winning **24/24 weeks**) and Capacity Rule `0.04256` (**−11.84%**).
- **Held-out Test (52 Feb–Mar weeks × 3 scenarios):** PPO mean cost **`0.01533`** vs. Market `0.01589` (**−3.51%**, winning **52/52 weeks**) and Capacity Rule `0.01846` (**−16.92%**), beating Market across all three scenarios (`mild` −14.7%, `moderate` −8.2%, `severe` −3.2%), keeping `charge ≈ 0.0001`, and producing **6% smoother** hourly prices (`jump = 0.00058` vs. `0.00062`).
- **14-day continuous replays (`modeltesting.ipynb`):** Shaves **931–1,430 kWh** of grid overload per 14-day severe-capacity window with `+0.016` to `+0.027 NOK/kWh` mean price delta.

## 5. Limitations

Household contract and static survey descriptors are assumed stable across the observation period. Temperature is a regional ERA5-Land reanalysis proxy. Forecast improvements and simulator optimization cannot establish causal demand response to prices; cross-simulator transfer (evaluating PPO on reserved seed 2026) remains a planned next validation step.
