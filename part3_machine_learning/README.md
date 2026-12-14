# Part 3: Machine Learning and AI

> **Accident data:** no real accident dataset was sourced. The classification task uses the **documented proxy label** from the capstone brief: `high_risk = 1` when congestion is High/Severe (top two quartiles of `traffic_volume`) **and** the weather is severe (Thunderstorm, Snow, Squall) or low-visibility (Mist, Fog, Haze, Smoke). The proxy demonstrates the classification workflow only. It does **not** predict real accidents. See `responsible_ai_report.pdf`, section 2.

## Structure

```
part3_machine_learning/
├── run_all.py                       # runs every stage below in order (use --fresh to reset MLflow)
├── src/
│   ├── common.py                    # paths, shared feature set, proxy label, chronological split
│   ├── train_supervised.py          # Task 1: regression + classification (3 algorithms each), MLflow, registry
│   ├── unsupervised.py              # Task 2: K-means (k=6; elbow, silhouette, Davies-Bouldin, Calinski-Harabasz) + Apriori
│   ├── deep_learning.py             # Task 3/4: LSTM forecaster, LSTM permutation importance, SHAP, int8 quantisation
│   └── export_mlflow_summary.py     # Task 6.2: readable export of runs + model versions
├── notebooks/part3_walkthrough.ipynb   # executed notebook: every result, live recommender + API calls
├── models/                          # joblib/pt models, champions, model_registry.json
├── mlflow/
│   ├── mlflow.db                    # MLflow tracking + model registry (sqlite backend)
│   ├── artifacts/                   # logged models and artifacts
│   ├── runs_summary.csv             # every run: params + metrics
│   └── MODEL_VERSIONS.md            # registered models, versions, @champion aliases, metrics
├── recommendation_system/recommender.py   # Task 5: travel-time recommender (CLI + class) + 2018 backtest
├── deployment/
│   ├── app.py                       # Task 6.3: FastAPI mock-up (/health, /predict/volume, /predict/risk, /recommend)
│   ├── test_api.py                  # 11 automated request/response checks (TestClient)
│   └── sample_api_responses.json
├── monitoring/
│   ├── monitor.py                   # Task 6.4/6.5: error + feature drift, PASS/ALERT
│   ├── monitoring_dashboard.html    # open in a browser: status banner, charts, per-batch table
│   ├── monitoring_report.csv / monitoring_status.json
│   └── prediction_log.csv           # audit trail of API predictions
├── results/                         # metrics CSVs, cluster profiles, rules, SHAP importances, figures/, logs/
└── responsible_ai_report.md / .pdf  # Task 7
```

## How to run

```bash
pip install -r requirements.txt                    # from the repository root
python part2_python/pipeline.py                    # Part 2 creates the feature table used here
python part3_machine_learning/run_all.py --fresh   # about 2 minutes on a laptop CPU
```

Individual stages, from `part3_machine_learning/`:

```bash
python src/train_supervised.py
python src/unsupervised.py
python src/deep_learning.py
python recommendation_system/recommender.py --day-type weekday --earliest 9 --latest 15
python recommendation_system/recommender.py --date 2018-10-15 --weather Rain --temp 8 --earliest 15 --latest 19 --json
uvicorn deployment.app:app --port 8000             # then open http://127.0.0.1:8000/docs
python deployment/test_api.py
python monitoring/monitor.py
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db   # browse experiments, runs and model versions
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/predict/volume -H "Content-Type: application/json" \
     -d '{"date_time": "2018-10-15T08:00:00", "weather_main": "Snow", "temp_c": -5}'
# {"date_time":"2018-10-15T08:00:00","predicted_volume":5227,"congestion_category":"Severe","model_version":"traffic_volume_regressor@champion"}
```

## Models and results (hold-out: Jan to Sep 2018, trained on Oct 2012 to Dec 2017)

Common feature set (30 features): hour, day of week, month, weekend, holiday and rush-hour flags; sin/cos of hour, weekday and month; 10 weather one-hots, weather severity, precipitation, low-visibility and severe-weather flags; temperature, rain, snow and cloud cover.

| Task | Model | Key result |
|---|---|---|
| Regression (volume) | Ridge / Random Forest / **LightGBM** | MAE 538 / 218 / **215**; R² 0.876 / 0.965 / **0.966** |
| Classification (proxy risk) | Logistic / **Random Forest** / LightGBM | F1 0.873 / **0.928** / 0.925; ROC AUC 0.996 / **0.998** / 0.997 |
| Clustering | K-means, k = 6 | overnight (weekday / weekend), adverse-weather off-peak, weekend daytime, weekday AM peak, weekday PM peak. k evaluated with elbow, silhouette, Davies–Bouldin and Calinski–Harabasz (they disagree, so k is chosen for interpretability; DB improves most from k = 5 to 6) |
| Association rules | Apriori, 190 rules → congestion | e.g. *Weekday ∧ AM peak ∧ Mild → Severe* (conf 0.92, lift 3.69) |
| Deep learning | LSTM next-hour forecaster | MAE **165** (R² 0.984) vs 567 seasonal naive and 216 for the no-lag champion |
| Explainability | Permutation importance **on the LSTM itself** + SHAP TreeExplainer on a same-input LightGBM and on the demand model | LSTM: shuffling recent volume adds +1,126 MAE and time of day +708; weather inputs add < 5. SHAP agrees: last-hour volume and hour of day dominate; weather ranks last. |
| Advanced technique | **MLflow** (+ int8 quantisation) | 15 tracked runs, 3 registered models with versions and `@champion` aliases. Quantisation: −69% size, +5.8% MAE. |
| Recommendation | Model + history blend, **backtested on actual 2018 traffic** (history limited to ≤ 2017) | Weekday 09–15: advised hour quieter than the "avoid" hour on 98.9% of 188 days, 21.8% less actual traffic. Weekday 06–21: 100% of days, 57% less. Weekend: 100% of 78 days, 46% less. |
| Monitoring | MAE ratio + calibrated PSI | 2 production ALERTs (Jan and Apr 2018 snowstorms); all 3 synthetic stress tests detected |

Full methodology and discussion: `../final_capstone_report.pdf`. Model versions: `mlflow/MODEL_VERSIONS.md`.

## Logging

Every script uses `logging.getLogger(__name__)`. Handlers are configured only in each script's `main()` (via `common.setup_logging`): console plus a log file in `results/logs/<stage>.log`. INFO marks milestones (data loaded, model trained or saved, file written). WARNING marks recoverable events (anomalous hours excluded, monitoring ALERTs). ERROR (with traceback) marks a stage that cannot complete. The recommender CLI shows only warnings on screen, so its answer, printed with `print()`, stays readable.

## Notes and limitations

* MLflow uses a SQLite backend (the file store is deprecated in MLflow 3). The artifact paths stored in `mlflow.db` are absolute to the machine that created them. On another machine, run `run_all.py --fresh` to regenerate them. The API and recommender load the portable copies in `models/`.
* Randomness is seeded (`random_state=42`, `torch.manual_seed(42)`), so reruns reproduce the reported metrics.
* Scaling inside the models is fitted on training data only (`StandardScaler` inside sklearn pipelines; the LSTM uses training-period statistics).
