# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

NUS SoC **AI, ML and Data Science** programme, capstone project (Han Song).

An end-to-end traffic intelligence solution built on the **Metro Interstate Traffic Volume** dataset: 48,204 hourly records of westbound I-94 traffic near Minneapolis–St Paul (Oct 2012 to Sep 2018), with weather and US holiday information. The three parts build on each other: **Part 1** analyses the data with SQL, statistics, probability and Power BI. **Part 2** turns those findings into a logged, reproducible Python pipeline and CLI. **Part 3** reuses the Part 2 feature table for ML/DL models, explainability, MLflow, a recommender, an API, monitoring and a responsible-AI review.

> **Accident data:** no real accident dataset was sourced. Part 3's classifier predicts the **documented proxy label** from the brief: High/Severe congestion together with severe (Thunderstorm, Snow, Squall) or low-visibility (Mist, Fog, Haze, Smoke) weather. It demonstrates the workflow only and does **not** predict accidents.

**Reports:** [`final_capstone_report.pdf`](final_capstone_report.pdf) · [`part1_data_analytics/insights_report.pdf`](part1_data_analytics/insights_report.pdf) · [`part2_python/part2_report.pdf`](part2_python/part2_report.pdf) · [`part3_machine_learning/responsible_ai_report.pdf`](part3_machine_learning/responsible_ai_report.pdf)

![Power BI dashboard](part1_data_analytics/powerbi/screenshots/02_dashboard_overview.jpg)

## Repository structure

```
smart-city-traffic-capstone/
├── data/raw/Metro_Interstate_Traffic_Volume.csv   # provided dataset (unchanged)
├── part1_data_analytics/
│   ├── sql/              # SQLite load + 14 analysis queries, traffic.db, results/
│   ├── statistics/       # descriptive stats, correlation, probability (+ results/)
│   ├── powerbi/          # .pbix, Power Query M, DAX, screenshots, README with answers
│   └── insights_report.pdf
├── part2_python/
│   ├── pipeline.py               # entry point: load -> validate -> clean -> features -> figures
│   ├── feature_engineering.py
│   ├── visualizations.py
│   ├── cli_app/traffic_cli.py    # mini analytics app (6 commands)
│   ├── figures/                  # 6 PNG figures
│   ├── output/                   # traffic_clean.csv, traffic_features.csv
│   ├── pipeline.log              # sample log (INFO run); pipeline_debug_sample.log (DEBUG run)
│   ├── part2_report.pdf
│   └── README.md
├── part3_machine_learning/
│   ├── src/                      # common.py, train_supervised.py, unsupervised.py, deep_learning.py, export_mlflow_summary.py
│   ├── notebooks/                # executed walkthrough notebook
│   ├── models/                   # trained models + model_registry.json
│   ├── mlflow/                   # MLflow tracking DB, artifacts, runs_summary.csv, MODEL_VERSIONS.md
│   ├── deployment/               # FastAPI app + tests + sample responses
│   ├── recommendation_system/    # travel-time recommender
│   ├── monitoring/               # drift monitoring + PASS/ALERT dashboard
│   ├── results/                  # metrics, cluster profiles, rules, SHAP, figures, logs
│   ├── run_all.py
│   ├── responsible_ai_report.pdf
│   └── README.md
├── tests/                        # 23 pytest tests (pipeline, features, CLI, model inputs)
├── tools/                        # report builder (Markdown -> PDF), all-in-one generator, stylesheet
├── capstone_all_in_one.py        # every Python module in one runnable file (Parts 1-3)
├── final_capstone_report.pdf
└── requirements.txt
```

## Tools and technologies

SQLite · Python 3.13 (pandas, NumPy, SciPy, Matplotlib) · Power BI Desktop (Power Query, DAX) · scikit-learn · LightGBM · PyTorch · SHAP · mlxtend · MLflow · FastAPI/uvicorn · Git/GitHub.

## How to run

**Option A: one file.** [`capstone_all_in_one.py`](capstone_all_in_one.py) contains every Python module of the project and runs Parts 1–3 in order (about 3 minutes on a laptop CPU). It needs only the dataset in `data/raw/` and creates every folder and output itself:

```bash
pip install -r requirements.txt
python capstone_all_in_one.py              # or: --parts 1 2   /   --keep-mlflow
```

It was checked from an empty folder: every SQL result, statistic, cleaned/feature table, cluster, rule, recommendation and model metric matches the multi-file run exactly. Only timestamps and training times differ. It is generated from the modules by `tools/build_all_in_one.py`, so the two versions cannot drift apart.

**Option B: individual scripts.**

```bash
git clone https://github.com/geeky93/smart-city-traffic-capstone.git
cd smart-city-traffic-capstone
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1
python part1_data_analytics/sql/run_sql_analysis.py
python part1_data_analytics/statistics/stats_probability.py
# Power BI: open part1_data_analytics/powerbi/Traffic_Intelligence_Dashboard.pbix (see powerbi/README.md)

# Part 2
python part2_python/pipeline.py                 # add --debug for DEBUG-level intermediate values
python part2_python/cli_app/traffic_cli.py peaks --day-type weekday --top 5
python part2_python/cli_app/traffic_cli.py best-time --day-type weekday --from 7 --to 19

python -m pytest -q                             # 23 automated tests
python part2_python/cli_app/traffic_cli.py interactive   # guided menu version of the CLI

# Part 3 (needs the Part 2 output)
python part3_machine_learning/run_all.py --fresh   # about 2 minutes on a laptop CPU
cd part3_machine_learning && uvicorn deployment.app:app --port 8000   # API docs at /docs
python recommendation_system/recommender.py --day-type weekday --earliest 9 --latest 15
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db
```

## Mini application (Part 2)

| Command | Example | Answers |
|---|---|---|
| `lookup` | `--datetime "2017-05-10 08:00"` | traffic, level and weather at an hour vs its typical value |
| `day` | `--date 2017-07-04` | hour-by-hour table for a date |
| `peaks` | `--day-type weekday --top 5` | busiest hours and % congested |
| `compare` | `--hour 8` | weekday vs weekend vs holiday |
| `best-time` | `--day-type weekday --from 7 --to 19 --weather Snow` | recommended low-traffic window |
| `summary` | `--year 2017` | headline statistics |
| `interactive` | (no flags) | numbered menu that prompts for each input with defaults |

## Machine learning models (Part 3)

| Task | Champion | Hold-out (Jan to Sep 2018) |
|---|---|---|
| Traffic volume regression | LightGBM (vs Ridge, Random Forest) | MAE 215, R² 0.966 |
| Proxy-risk classification | Random Forest (vs Logistic, LightGBM) | F1 0.928, ROC AUC 0.998 |
| Next-hour forecasting | LSTM (64 units, 24 h lookback) | MAE 165, R² 0.984 |
| Clustering / rules | K-means k = 6; Apriori, 190 rules | 6 interpretable traffic regimes (4 quality metrics); top lift 3.81 |
| Recommendation | Model + history blend | Backtest on actual 2018 traffic: advice right on 98.9–100% of days |

Model versions and metrics are in `part3_machine_learning/mlflow/MODEL_VERSIONS.md`. The models are explained with SHAP. MLflow is the advanced technique, with int8 quantisation as a second one.

## Logging configuration

* Every module uses `logging.getLogger(__name__)`. Handlers are configured **only in entry-point scripts**.
* **Part 2:** `pipeline.py` logs to the console and to `part2_python/pipeline.log` (overwritten each run). The CLI logs to `part2_python/cli_app/cli_app.log`, with only WARNING and above shown on screen so the answers stay readable.
* **Part 3:** each stage logs to the console and to `part3_machine_learning/results/logs/<stage>.log`.
* **Format:** `timestamp | level | module | function | message`.

| Level | Meaning in this project |
|---|---|
| DEBUG | internal values for troubleshooting (quartile thresholds, monthly medians, scaling parameters); only with `--debug` |
| INFO | normal milestones: data loaded (rows × columns), step completed, file or figure saved (with path), model trained, CLI command and arguments |
| WARNING | recoverable changes and events: rows dropped, modified or imputed (with count and reason), anomalies excluded, monitoring ALERTs |
| ERROR | the run cannot continue (missing file, schema failure: logged with traceback, then a clean exit) or invalid CLI input (one clear line, no traceback) |

`print()` is used only for answers shown to a CLI user (`traffic_cli.py`, `recommender.py`).

## Assumptions and limitations

* One sensor, one direction. 22.8% of hours are missing (including Aug 2014 to Jun 2015), so results do not generalise city-wide.
* Repeated hours are collapsed to one row per hour, keeping the most severe weather. Impossible values are imputed with the median of the same year-month. The target is never imputed; 18 outage hours are flagged and excluded from training.
* The chronological split (train ≤ 2017, test 2018) gives honest forward-looking metrics. Congestion quartiles follow the brief's definition (computed on the full dataset).
* MLflow artifact paths in `mlflow.db` are machine-specific. Run `run_all.py --fresh` to regenerate them locally.
* See `part3_machine_learning/responsible_ai_report.pdf` for bias, fairness, governance and sustainability.
