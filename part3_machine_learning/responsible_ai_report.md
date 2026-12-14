# Responsible AI Report: Bias, Fairness, Governance and Sustainability

<p class="subtitle">Smart City Traffic Intelligence capstone · Part 3, Task 7 · Han Song · NUS SoC AI, ML and Data Science</p>

> **Disclosure.** No real accident dataset was sourced. The classification model predicts a **documented proxy label**, `high_risk`, defined in the capstone brief. It is *not* an accident prediction and must not be used as one.

## 1. Sampling and coverage limitations

| Limitation | Evidence from this project | Consequence |
|---|---|---|
| **One sensor, one direction** | MnDOT ATR station 301, westbound I-94 only | Results describe one corridor. They say nothing about eastbound traffic, local roads or other neighbourhoods, so they cannot support city-wide or equity-sensitive decisions on their own. |
| **Large coverage gaps** | 22.8% of hours missing, including a **308-day gap (Aug 2014 to Jun 2015)**. 2012 covers only 24% of the year. | Yearly totals are misleading (Part 1). Seasonal patterns for 2014–15 are missing, and winter is under-represented in some years. |
| **Duplicated and partial labels** | 7,612 repeated-hour rows; holidays labelled only at 00:00 | Unadjusted counts overstate total volume by ~18%, and holiday effects are under-learned unless corrected (corrected in Part 2). |
| **Rare conditions** | Squall 4 h, Smoke 20 h, Holiday 1,203 h (3%); only 167 holiday hours and 520 snow hours in the 2018 test set | Estimates for rare conditions are unstable, and their errors are high (Section 3). |
| **Changing weather reporting** | Weather-mix PSI between the *same month* of different training years reaches 1.5 (95th percentile) | Weather labels are not consistent over time. Models that rely on them can drift for reasons unrelated to traffic. |
| **Volume only** | No speed, travel time, incidents, vehicle mix or trip purpose | "Congestion" is inferred from volume. A high-volume, free-flowing hour cannot be told apart from a slow, low-volume hour (e.g. during a blizzard). |
| **Sensor faults** | 18 daytime hours under 100 vehicles; 10 readings of 0 K; 1 rain value of 9,831 mm | Faults look like real events unless they are flagged. They were flagged and excluded from training, not deleted. |
| **No demographic data** | None | Fairness across *groups of people* cannot be measured directly. We can only measure fairness across **conditions and time periods**, which act as proxies for who travels then (e.g. shift workers at night, holiday travellers). |

## 2. Proxy label: definition and risks

`high_risk = (congestion_category ∈ {High, Severe}) AND (weather ∈ {Thunderstorm, Snow, Squall} OR low visibility {Mist, Fog, Haze, Smoke})`. Positive rate: **7.9%** of hours.

* **It is a deterministic relabelling, not ground truth.** The label is a rule applied to observed columns. The weather half is visible in the features, so the classifier mostly has to learn *when* volume is high. That is why ROC AUC reaches **0.998**. The score measures how well the model reproduces the rule, not how well it predicts danger.
* **It builds in an assumption that is probably wrong at the margins.** Crash risk per vehicle is often higher at **low volume and high speed**, e.g. snow at night. The proxy labels all 4,520 hours in the "Adverse weather, off-peak" cluster as *not risky*. A system using it would systematically **under-protect night-time and off-peak travellers**.
* **Rain is excluded by definition.** Rain and drizzle are not in the brief's severe list, so **0 of 769 rain hours** in the test set can be positive, even when roads are wet and busy.
* **The threshold is relative.** "High" means above the median of *this sensor's* history. If overall traffic grows, more hours become "high risk" with no change in actual danger.
* **Misuse risk.** If the scores drove enforcement, resource deployment or insurance-type decisions, the errors above would turn into unequal treatment. Mitigation in this project: the API returns a `note` field on every risk response stating that it is a proxy, and the README states the same.

## 3. How errors are distributed

Regression champion (LightGBM), 2018 hold-out (overall MAE 215, 6.5% of mean volume):

| Condition | Hours | Mean volume | MAE | MAE as % of mean | Bias (pred − actual) |
|---|---|---|---|---|---|
| Weekday | 4,504 | 3,629 | 188 | **5.2%** | +16 |
| Weekend | 1,862 | 2,664 | 267 | 10.0% | +7 |
| **Holiday** | 167 | 2,453 | **387** | **15.8%** | **+149** |
| Clear | 2,328 | 2,990 | 188 | 6.3% | −2 |
| Rain | 769 | 3,486 | 165 | 4.7% | −3 |
| **Snow** | 520 | 2,802 | **544** | **19.4%** | **+311** |
| Night 00–05 | 1,624 | 842 | 87 | 10.3% | −3 |
| Winter (Dec–Feb) | 1,414 | 3,183 | 273 | 8.6% | 0 |

* **Snow is the main blind spot.** Error is nearly **3× the clear-weather level**, and the model **over-predicts** by about 311 vehicles per hour. It expects normal commuting while people actually stay home or travel slowly. Monitoring confirmed this independently: the only two production alerts (Jan and Apr 2018) trace to snowstorm days, 22 Jan and the 14–15 Apr blizzard, when errors reached 1,000–1,800 vehicles per hour. SHAP shows why: `wx_Snow` adds only about −56 vehicles to a snowy 08:00 prediction.
* **Holidays are poorly served.** Error is 3× the weekday level, with systematic over-prediction. Holidays are rare (3% of training hours) and each one behaves differently.
* **Relative error is worse at night and on weekends.** Absolute errors are small, but recommendations to off-peak travellers (often shift workers) are proportionally less reliable.
* **The classifier fails unevenly too.** The false-positive rate under **snow is 21.6%**, against ≤ 2% for fog, haze and mist. Snow hours would be flagged as "high risk" far more often than the rule warrants.

**Mitigations (recommended before any operational use):** add event features (snow depth and accumulation, road-surface status, school calendars, events); reweight or oversample rare conditions; use a dedicated holiday calendar with observed-day logic; release-gate on **per-segment** metrics (e.g. no segment MAE above 2× the overall level); return prediction intervals and abstain ("low confidence") in snow and on holidays; validate the risk model against real MnDOT crash records.

## 4. Governance: oversight before real-world use

1. **Purpose limitation and documentation.** Publish a model card per model: intended use (traveller information and planning), out-of-scope uses (enforcement, safety-critical dispatch), the training period, the proxy disclosure and the per-segment metrics above.
2. **Human in the loop.** Recommendations to the public are advisory. Any operational action (ramp metering, signal plans, crew deployment) needs sign-off by a traffic engineer who can see the model's confidence and recent monitoring status.
3. **Staged release.** Run a shadow deployment for at least one full season, including a winter, comparing predictions with outcomes. Promote via the MLflow `@champion` alias only when a model beats the current one **overall and in every monitored segment**. Keep previous versions registered so rollback takes one step.
4. **Monitoring with named ownership.** The PASS/ALERT dashboard (Task 6.5) needs an accountable owner, a response playbook (check sensor health → check weather feed → retrain or roll back), and retraining triggers: two consecutive ALERT months or any data-feed change.
5. **Auditability.** Every API prediction is appended to `monitoring/prediction_log.csv` with the model version. MLflow keeps parameters, metrics and artifacts for every run.
6. **Privacy and data quality.** The current data is aggregate counts with no personal data. Adding GPS, camera or app data would require a privacy impact assessment, data minimisation and retention limits. Sensor maintenance logs should be linked so that outages are not mistaken for real behaviour.
7. **Equity review.** Before scaling beyond one corridor, check whether recommendations systematically favour people with flexible schedules, and whether congestion relief on one road shifts traffic into residential streets.

## 5. Sustainability and resource trade-offs

| Model | Training time (2 vCPU) | Size | Hold-out MAE | Note |
|---|---|---|---|---|
| Ridge baseline | 0.02 s | < 0.01 MB | 538 | Cheapest, but too inaccurate |
| Random Forest | 3.6 s | 9.3 MB | 218 | 25× larger than LightGBM for no gain |
| **LightGBM (champion)** | **0.5 s** | **0.38 MB** | **215** | Best accuracy per unit of compute |
| LSTM (next-hour, fp32) | 20 s | 0.10 MB | 165 | Needs the last 24 h of data; 40× LightGBM training time |
| LSTM int8 (quantised) | n/a | 0.03 MB (−69%) | 175 (+5.8%) | Smaller, but *slower* on this CPU |
| LightGBM, same inputs as LSTM | not timed | 1.2 MB | **142** | Beats the LSTM on the same information |

* **Choose the simplest adequate model.** On the same inputs, a gradient-boosted tree beat the LSTM (MAE 142 vs 165) at a fraction of the compute. For this tabular, single-sensor problem, deep learning adds cost without adding accuracy. In production I would deploy LightGBM and keep the LSTM as a research baseline.
* **Quantisation is a context-dependent saving.** Int8 cut model size by 69%, which matters on memory-constrained roadside devices. On a server CPU, latency got *worse* (6.2 → 7.7 ms per 512 predictions) and error rose 5.8%, so it is not worth it here.
* **The footprint is small and should stay small.** The whole Part 3 pipeline (7 stages, 15 MLflow runs) runs in about **110 s**. At an assumed ~30 W average draw, that is ≈ 0.001 kWh, or roughly **0.4 g CO₂e** at Singapore's grid factor (~0.41 kg/kWh). This is an order-of-magnitude illustration, not a measurement. Monthly retraining is enough given the drift observed. Hourly retraining or large hyperparameter sweeps would multiply cost for little gain.
* **System-level effects matter more than compute.** The recommender's main sustainability benefit is peak spreading: the recommended window carries 21–59% fewer vehicles than the worst window. If many drivers follow the same advice, though, the peak simply moves (herding), and easier off-peak travel can induce new trips. Any deployment should monitor these feedback loops, e.g. by watching whether the "best" window's volume rises after launch.
