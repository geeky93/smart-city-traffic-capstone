# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

<p class="subtitle">Final capstone report · NUS SoC AI, ML and Data Science · Han Song<br>Dataset: Metro Interstate Traffic Volume, 48,204 hourly records, westbound I-94 (MnDOT ATR station 301), Oct 2012 to Sep 2018<br>Repository layout: <code>part1_data_analytics/</code> · <code>part2_python/</code> · <code>part3_machine_learning/</code> (each folder has its own README)</p>

> **Accident data statement:** no real accident dataset was sourced. The classification task uses the documented **proxy label** defined in the brief (High/Severe congestion together with severe or low-visibility weather). It demonstrates the workflow only and does not predict accidents.

## Executive summary

| Question | Answer |
|---|---|
| When is I-94 congested? | Weekday 07:00–08:00 and 15:00–17:00: **81% of those hours exceed 5,500 vehicles**, against 0.4% of weekend hours. |
| Does weather drive congestion? | Barely. Clear skies *look* 26% less congested (odds ratio 0.735), but this falls to **1.006** once hour of day is controlled for. **Snow** is the one real exception (about −8% daytime volume, and the largest model errors). |
| Is traffic growing? | Raw totals mislead because of coverage gaps. Per recorded hour, **2017 was +5.7% vs 2016**. |
| How well can we predict volume? | LightGBM on calendar and weather features: **MAE 215 vehicles/h, R² 0.966** on unseen 2018 data. Next-hour LSTM: **MAE 165**. LightGBM with the same 24-hour history: MAE 142. |
| What should travellers do? | Weekday trips within business hours: travel **10:00–11:00 rather than 15:00–16:00** (21% fewer vehicles). With flexible timing, evenings after 20:00 carry about 54% less traffic than 16:00. Backtested on actual 2018 traffic, the advice held on 98.9–100% of days. |
| Is it safe to deploy? | As an advisory tool, with monitoring. **Not** for safety decisions: the risk label is a proxy, and snow and holiday errors are 3× the norm (see `responsible_ai_report.pdf`). |

![Hourly demand by day type (Part 2, figure 1)](part2_python/figures/fig01_hourly_profile_by_day_type.png){width=72%}

**How the parts connect.** Part 1 established the facts and data-quality issues (repeated hours, 0 K readings, the 2014–15 gap). Part 2 turned these into a logged, reproducible pipeline that produces one clean row per hour and 41 engineered features. Part 3 reuses that feature table unchanged for every model, the recommender, the API and the monitoring.

<div class="pagebreak"></div>

## Part 1: Data analytics

**SQL (SQLite).** `run_sql_analysis.py` loads the CSV, verifies the row count (48,204 rows, 40,575 distinct hours) and runs 14 named queries from `02_traffic_analysis.sql`.

* *Annual trends 2012–2017:* raw totals were 8.2 M, 28.2 M (+243%), 15.7 M (−44%), 14.2 M (−10%), 29.5 M (+108%) and 35.4 M (+20%). These swings follow coverage (24% → 83% → 51% → 41% → 89% → 99.5% of hours recorded), not demand. Average volume per recorded hour is stable (3,194–3,377), and 2017 is the only material increase (+5.7%; weekday +5.1%, weekend +8.0%).
* *Holiday temperatures:* Labor Day cooled from 22.2 °C to 18.1 °C by 2017 (−3.8 °C). New Year's Day 2015 falls inside the sensor gap; New Year's Day was −6.1 °C in 2016 and −1.3 °C on Mon 2 Jan 2017 (+4.8 °C). Every holiday ran 33–48% below a normal same-weekday day regardless of temperature, so the temperature changes are not relevant to traffic. The holiday effect dominates.

**Statistics.** Mean 3,260 · median 3,380 · SD 1,987 · variance 3.95 M · range 0–7,280 · CV 61%. Variability is extreme and the distribution is multi-modal (night, shoulder and day modes), so the average is a poor planning number. Temperature–volume **r = 0.132** (95% CI 0.124–0.141), a weak positive relationship explaining 1.75% of the variance. It is confounded by time of day and season, so it is not causal.

**Probability (congestion > 5,500).** P(C) = 0.147 · P(Clear) = 0.278 · P(C ∩ Clear) = 0.037 · P(Clear | C) = 0.248 · P(High temp | C) = 0.263. Since 0.037 ≠ 0.147 × 0.278 = 0.041 (χ² p < 0.001), weather and congestion are not strictly independent. The odds ratio for Clear vs Cloudy is 0.735, but the Mantel–Haenszel ratio stratified by hour is 1.006, so the association is a time-of-day artefact.

**Power BI.** Power Query prep: types fixed (including the auto-detected integer `rain_1h`), "None" holidays and 0 K temperatures set to null, text standardised, and Hour, °C and Traffic Category added. The dashboard has 4 KPI cards (48,204 hours · 3,260 avg · 8.1 °C · 14.73% congested), slicers for Hour, Weather and Category, and four charts. Answers: 2017 had the highest daily average (3,348); the 2017 hourly peak is 16:00 (5,798); highest weather average is Clouds (3,618), lowest Squall (2,062), gap **1,557**; higher traffic at 20–35 °C; outliers are night lows, outages and 0 K readings.

![](part1_data_analytics/powerbi/screenshots/02_dashboard_overview.jpg){width=88%}

## Part 2: Python pipeline

`pipeline.py` (the entry point) runs **load → validate → clean → features → figures** with `logging.getLogger(__name__)` in every module. Handlers (console and `pipeline.log`) are configured only in the entry point, with the format `timestamp | level | module | function | message`. Levels are used consistently: DEBUG for intermediate values (`--debug` only), INFO for milestones, WARNING for every row dropped, modified or imputed (with count and reason), and ERROR with `exc_info` followed by a clean exit with status 1.

* **Cleaning** (each step logged separately): 1,730 inconsistent weather labels lower-cased · 17 exact duplicates dropped · holiday labels spread from 00:00 to the whole day (+1,348 rows) · 7,612 repeated-hour rows collapsed, keeping the most severe weather · 10 temperatures of 0 K and 1 rainfall of 9,831 mm/h imputed with the **median of the same year-month** (loop over months) · 18 daytime near-zero counts flagged, not deleted · missing values handled explicitly (target never imputed; numeric weather by monthly median; categorical by monthly mode; the source has no true nulls) · the 22.8% coverage gap logged. Result: 40,575 × 11.
* **Features** (40,575 × 52): time, cyclical (sin/cos of hour, weekday, month), 10 weather one-hots, severity score and flags, scaled numerics (z-score temperature, min-max clouds, log + min-max rain/snow), and the target `congestion_category` from quartiles (Q1 1,248 / Q2 3,427 / Q3 4,952, logged at DEBUG).
* **Visualisations** (6): commuter double peak vs weekend plateau; Tue–Thu afternoon hotspot; multi-modal distribution; weather effect mostly vanishing within fixed hours except snow (−8%); near-flat temperature effect within comparable hours; monthly trend with the sensor gap.
* **CLI** (`cli_app/traffic_cli.py`): six commands (`lookup`, `day`, `peaks`, `compare`, `best-time`, `summary`) plus an `interactive` guided menu with defaults, and worked examples in `--help`. Each invocation is logged at INFO; invalid input produces a single ERROR line and exit code 2 (or, in the menu, an error message and the menu again).
* **Tests and documentation:** 23 pytest tests (loading errors, schema, every cleaning step, feature ranges, CLI error paths and logging). `FEATURE_DICTIONARY.md` documents all 52 columns.
* **Git:** incremental, descriptive commits per task (see repository history).

## Part 3: Machine learning and AI

**Common setup.** Every model uses the same 30 features: calendar, weekend/holiday/rush-hour flags, sin/cos of hour, weekday and month, weather one-hots, severity, precipitation/visibility flags, temperature, rain, snow and clouds. The split is **chronological**: train Oct 2012 to Dec 2017 (34,024 h), test Jan to Sep 2018 (6,533 h), with no shuffling, so the test simulates the future. The 18 flagged anomaly hours are excluded.

### Task 1: Supervised models

| Regression (traffic volume) | MAE | RMSE | R² | Train time |
|---|---|---|---|---|
| Ridge (baseline) | 537.8 | 696.4 | 0.876 | 0.02 s |
| Random Forest | 217.8 | 371.2 | 0.965 | 3.6 s |
| **LightGBM (tuned)** | **215.4** | **361.9** | **0.966** | 0.5 s |

| Classification (proxy risk, 7.9% positive) | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression (balanced) | 0.974 | 0.780 | 0.992 | 0.873 | 0.996 |
| **Random Forest** | **0.986** | 0.876 | 0.987 | **0.928** | **0.998** |
| LightGBM | 0.986 | 0.888 | 0.965 | 0.925 | 0.997 |

The tree ensembles cut the linear baseline's error by 60%, because the interaction of hour and day type is non-linear. LightGBM was tuned with a time-aware validation split (Oct–Dec 2017; 3 configurations tracked in MLflow) and chosen as champion: it is as accurate as the forest and 25× smaller. The classifiers' near-perfect AUC is expected rather than impressive. The proxy label is a rule over observed columns, and its weather half is visible in the features, so the models are effectively learning *when* congestion is High or Severe.

### Task 2: Unsupervised learning

**K-means** on standardised hour (sin/cos), weekend/holiday flag, weather severity, temperature and volume. k = 2–9 was evaluated with four measures, and they disagree: the silhouette is almost flat (0.237–0.252), Davies–Bouldin keeps improving as k grows, and Calinski–Harabasz prefers small k. No k is clearly best on geometry alone, so **k = 6** was chosen for interpretability. It is the smallest k that isolates an adverse-weather segment and separates the AM and PM peaks, and Davies–Bouldin improves most sharply from k = 5 to 6 (1.536 → 1.431).

| Cluster | Share | Avg volume | Typical hour | Congested | Interpretation |
|---|---|---|---|---|---|
| Weekday overnight, calm | 21% | 1,375 | 04:00 | 0% | Free-flowing night |
| Weekend/holiday overnight | 13% | 1,342 | 06:00 | 0% | Quietest periods |
| Adverse weather, off-peak | 11% | 1,500 | 05:00 | 0% | Rain/snow at night (severity 3.5) |
| Weekend/holiday daytime | 15% | 3,992 | 14:00 | 2% | Leisure plateau |
| Weekday morning peak (cooler) | 20% | 5,162 | 09:00 | 34% | AM commute |
| Weekday afternoon/PM peak (warmer) | 20% | 5,091 | 16:00 | 40% | PM commute, the worst congestion |

**Association rules** (Apriori; items = time band, day type, weather group, temperature band, congestion level; 190 rules with confidence ≥ 0.5 and lift ≥ 1.2). The rules with the highest lift:

* *Weekend ∧ Night ∧ Snow/Storm → Low* (confidence 0.95, **lift 3.81**): snowy weekend nights are almost always quiet.
* *Weekday ∧ AM peak ∧ Mild → Severe* (confidence 0.92, lift 3.69): on a mild weekday morning, severe congestion is 3.7× more likely than average.
* *Weekday ∧ AM peak ∧ Low visibility → Severe* (confidence 0.91, lift 3.63): fog or mist does **not** stop the morning commute from reaching severe levels, which is a safety concern.
* *Weekend ∧ PM ∧ Rain → High* (confidence 0.92, lift 3.69): rainy weekend afternoons still bring high traffic.

### Task 3: Deep learning with explainability

An **LSTM** (1 layer, 64 units, PyTorch) reads the previous 24 hours (volume, calendar, weather) plus the target hour's known covariates and forecasts the next hour. There are 28,764 gap-free windows (train 20,460 / validation 2,057 / test 6,247). It was trained with Adam and early stopping on Oct–Dec 2017; training took 20 s on CPU.

| Next-hour forecast (2018) | MAE | R² |
|---|---|---|
| Persistence (t−1) | 588 | 0.830 |
| Same hour yesterday | 567 | 0.726 |
| Task 1 champion (no history) | 217 | 0.966 |
| **LSTM** | **165** | **0.984** |
| LightGBM on the same inputs | 142 | 0.988 |

The LSTM was explained in two complementary ways. **(1) Permutation importance on the LSTM itself:** each input was shuffled across test windows and the rise in MAE measured. Recent volume matters most (+1,126 MAE), then the time of day encoded in the history (+708) and of the target hour (+191), then weekend/day of week (+145, +127). Temperature adds +35, and weather severity, precipitation and visibility under +5 each. **(2) SHAP TreeExplainer** was applied to a LightGBM trained on *exactly the same windows and features*, as the brief allows. SHAP shows that the forecast is driven by the last hour's volume (mean |SHAP| 1,042), then the target hour of day (490), then the same hour yesterday (166). For the Task 1 demand model, hour of day dominates (`hour_cos` 1,178, `hour` 574), followed by day of week (260), the rush-hour flag (201) and weekend (86). Temperature (55) and every weather variable rank far lower, which confirms Part 1. A local waterfall plot for a snowy weekday 08:00 shows the model expecting 5,473 vehicles against an actual 4,475. The snow feature contributes only −56, which exposes the snow blind spot.

![](part3_machine_learning/results/figures/shap_summary_demand_model.png){width=58%}

### Task 4: Advanced technique: MLflow (plus model quantisation)

*Why:* the project produced 15 runs across 5 experiments (tuning, 3 regressors, 3 classifiers, LSTM variants, clustering, monitoring). Without tracking, the "which model, which parameters, which data" trail is lost. *How:* SQLite-backed tracking (`mlflow/mlflow.db`). Every run logs parameters, metrics, training time and model size, plus the model artifact. Models are registered as versions of `traffic_volume_regressor`, `accident_risk_classifier` and `traffic_lstm_forecaster`, and the best version receives the alias `@champion`. A readable export (`runs_summary.csv`, `MODEL_VERSIONS.md`) lets graders review everything on GitHub. *Value:* reproducibility, side-by-side comparison, one-step rollback, and an audit trail that feeds the monitoring stage. *Limitations:* the local SQLite store has no access control or multi-user server, stored artifact paths are machine-specific (fixed by `run_all.py --fresh`), and MLflow 3 needed explicit trust settings to serialise sklearn trees.

**Quantisation** (secondary technique): dynamic int8 quantisation of the LSTM cut model size by **69%** (0.102 → 0.032 MB) for a **+5.8% MAE** (165 → 175). On this CPU, latency *rose* from 6.2 to 7.7 ms per 512 predictions. Quantisation is worth it for memory-limited roadside devices, not for this server.

### Task 5: Recommendation system

`TravelTimeRecommender` scores every hour in the traveller's window with a **blend of 0.6 × champion-model forecast + 0.4 × historical median** for the same day type, hour and weather group. It ranks departure windows of the requested length and returns plain language. For example: *"For a typical weekday journey, consider travelling between 10:00 and 11:00, when traffic is expected to be around 4,480 vehicles per hour (high congestion). Avoid travelling between 15:00 and 16:00, when volumes typically reach 5,639 vehicles per hour (severe); travelling in the recommended window means about 21% less traffic."* Across 30 scenarios (3 day types × 5 weather types × 2 windows), the best window has 21–80% fewer vehicles than the worst. For snow on weekday peak hours, it adds *"allow extra time"*. It is available as a CLI, as a Python class, and through the API's `/recommend` endpoint.

**Backtest on actual 2018 traffic.** The recommender was rebuilt with history up to Dec 2017 only (the champion model is also trained only to 2017). It was then given each complete 2018 day's date, weather and temperature, and the advised hour was compared with what actually happened:

| Window | Days | Advised hour quieter than "avoid" hour | Actual traffic vs avoid hour | Vs window average | Advised hour among 3 quietest |
|---|---|---|---|---|---|
| Weekday 06–21 | 188 | 100% | −57% | −44% | 100% |
| Weekday 09–15 | 188 | 98.9% | −22% | −10% | 98.9% |
| Weekend 08–20 | 78 | 100% | −46% | −37% | 97.4% |

The advice is actionable and verified. Holidays (6 days) are the weak spot, with an 83% hit rate, which is consistent with the holiday errors in Task 7.

### Task 6: MLOps and deployment simulation

* **6.1 Versioning:** 3 versions per registered model, with metrics in `MODEL_VERSIONS.md` and `@champion` aliases (regressor v3 LightGBM, classifier v2 Random Forest).
* **6.2 Tracking:** as described in Task 4. `run_all.py --fresh` rebuilds every run from scratch in about 2 minutes with identical metrics (all seeds fixed).
* **6.3 Deployment:** a **FastAPI** mock-up with `/health`, `/predict/volume`, `/predict/risk` (which returns a proxy disclaimer) and `/recommend`. Inputs are validated by Pydantic (bad dates or unknown weather → HTTP 422). Every prediction is logged to `prediction_log.csv`. 11 automated request tests pass, and the API was verified live under uvicorn.
* **6.4 Monitoring:** each month of 2018 is treated as a production batch. Checks: **error drift** (MAE vs the 215 expected; alert if over 1.25×) and **feature drift** (PSI for temperature, weather mix and volume against the *same calendar month* in training years). Thresholds are **calibrated** to the 95th percentile of normal year-to-year variation. A plain 0.25 PSI threshold flagged 7 of 9 months, which is alert fatigue.
* **6.5 Alerting:** `monitoring_dashboard.html` shows a PASS/ALERT banner and a per-batch table, and every ALERT is logged as a WARNING. Result: **7 PASS, 2 ALERT** (Jan and Apr 2018). Both alerts trace to snowstorms (22 Jan; the 14–15 Apr blizzard), when the model over-predicted by 1,000–1,800 vehicles/h. All 3 synthetic stress tests were detected (sensor degradation → MAE 2.1×; heatwave → temperature PSI 3.5; weather-feed relabelling → weather PSI 2.6).

![](part3_machine_learning/results/figures/monitoring_dashboard.png){width=90%}

### Task 7: Responsible and sustainable AI (summary; full report in `part3_machine_learning/responsible_ai_report.pdf`)

* **Coverage:** one sensor and one direction; 22.8% of hours missing; rare conditions (4 squall hours); weather labelling that changes over the years.
* **Proxy-label risks:** it relabels observed columns rather than providing ground truth. It ignores low-volume, high-speed danger (all 4,520 adverse-weather night hours are labelled "safe"), and rain is excluded by construction.
* **Uneven errors:** snow MAE is **544 (19% of mean, +311 bias)** against 188 for clear weather; holidays 15.8% vs weekdays 5.2%; the classifier's false-positive rate in snow is 21.6%.
* **Governance:** model cards, human sign-off for operational actions, a shadow season including a winter, per-segment release gates, named monitoring owners, and audit logs.
* **Sustainability:** the whole Part 3 pipeline takes about 110 s on CPU (≈ 0.4 g CO₂e, an order-of-magnitude estimate). Choose LightGBM over the LSTM: it is more accurate on the same inputs at 1/40 of the training time. Watch for peak-shifting and induced demand from the recommender.

## Recommendations for the city

1. **Concentrate interventions on weekday 06:00–09:00 and 15:00–18:00**, the only periods with systemic congestion, and the ones where 2017 growth will bind first.
2. **Run a peak-spreading campaign** using the recommender's messages (e.g. 10:00–11:00 instead of 15:00), and monitor whether the "best" windows start filling up.
3. **Build a dedicated winter-storm playbook and model feature** (snow depth, road condition). Snow is where both the patterns and the models break.
4. **Fix data operations:** de-duplicate repeated hours, maintain the sensor (the 308-day gap), label holidays for the whole day, and report KPIs per recorded hour.
5. **Obtain real crash data** (MnDOT) before any safety use of the risk model, and keep all AI outputs advisory, monitored and versioned.

## Reproducing everything

```
pip install -r requirements.txt
python part1_data_analytics/sql/run_sql_analysis.py
python part1_data_analytics/statistics/stats_probability.py
python part2_python/pipeline.py            # add --debug for DEBUG-level logs
python part3_machine_learning/run_all.py --fresh
python tools/build_reports.py              # rebuild the PDF reports
```
