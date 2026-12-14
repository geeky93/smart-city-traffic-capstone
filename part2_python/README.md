# Part 2: Python Traffic Analytics Pipeline

A reproducible, fully logged pipeline that turns the raw I-94 CSV into clean, ML-ready data and figures, plus a small command-line app for querying the result.

## Structure

```
part2_python/
├── pipeline.py                 # ENTRY POINT: load -> validate -> clean -> features -> figures (configures logging)
├── feature_engineering.py      # time, cyclical, weather, scaled features + quartile congestion target
├── visualizations.py           # 6 Matplotlib figures (each save logged with its path)
├── cli_app/
│   ├── traffic_cli.py          # mini analytics app (6 commands)
│   ├── cli_app.log             # sample CLI log (INFO invocations + ERROR on bad input)
│   └── sample_session.txt      # 12 example commands and their output
├── figures/                    # fig01 ... fig06 (PNG)
├── FEATURE_DICTIONARY.md       # every one of the 52 output columns: group, type, meaning
├── output/
│   ├── traffic_clean.csv       # 40,575 hourly rows x 11 columns
│   └── traffic_features.csv    # 40,575 rows x 52 columns (input to Part 3)
├── pipeline.log                # sample log from a normal (INFO) run
├── pipeline_debug_sample.log   # sample log from a --debug run (shows DEBUG intermediate values)
├── part2_report.md / .pdf      # 1-2 page methodology and findings report
└── README.md
```

## How to run

```bash
pip install -r ../requirements.txt          # from the repository root: pip install -r requirements.txt
cd part2_python
python pipeline.py                          # normal run   -> pipeline.log
python pipeline.py --debug                  # also logs DEBUG intermediate values
python pipeline.py --input other.csv --log-file logs/run.log
```

The raw data is read from `../data/raw/Metro_Interstate_Traffic_Volume.csv`. The pipeline runs end to end in about 2 seconds and exits with status 0 on success or 1 on failure.

### Mini application

```bash
python cli_app/traffic_cli.py lookup    --datetime "2017-05-10 08:00"
python cli_app/traffic_cli.py day       --date 2017-07-04
python cli_app/traffic_cli.py peaks     --day-type weekday --top 5
python cli_app/traffic_cli.py compare   [--hour 8]
python cli_app/traffic_cli.py best-time --day-type weekday --from 7 --to 19 [--weather Snow] [--duration 2]
python cli_app/traffic_cli.py summary   --year 2017
python cli_app/traffic_cli.py interactive               # guided menu: prompts for each input, Enter = default
python cli_app/traffic_cli.py --help                    # all commands with worked examples
```

| Command | Purpose |
|---|---|
| `lookup` | traffic, congestion level and weather at a specific hour, compared with that weekday/hour's median |
| `day` | hour-by-hour table for one date |
| `peaks` | the busiest hours (weekday / weekend / holiday) with % of hours congested |
| `compare` | weekday vs weekend vs holiday averages (optionally for one hour) |
| `best-time` | recommended low-traffic travel window, optionally by weather and journey length |
| `summary` | headline statistics, optionally for one year |
| `interactive` | numbered menu that asks for each input (with defaults); invalid entries are logged as ERROR and the menu continues |

## Logging configuration

| Item | Setting |
|---|---|
| Loggers | `logging.getLogger(__name__)` in every module. The root logger is never used directly in library code. |
| Handlers | Configured **only** in the entry points: `pipeline.py` → console (stdout) + `pipeline.log` (overwritten each run). `traffic_cli.py` → `cli_app/cli_app.log` (INFO, appended) + console stderr (WARNING and above), so answers on stdout stay clean. |
| Format | `%(asctime)s \| %(levelname)-8s \| %(module)s \| %(funcName)s \| %(message)s` (timestamp, level, module, function, message) |
| Level | INFO by default. `--debug` sets DEBUG on the logger and both handlers. |

| Level | Used for (examples from `pipeline.log`) |
|---|---|
| **DEBUG** | Internal values for troubleshooting: per-column dtypes and nulls, monthly medians used for imputation, the 9,831 mm rain value, IQR fences, quartile thresholds (Q1 1,248 / Q2 3,427 / Q3 4,952), scaling parameters. Only shown with `--debug`. |
| **INFO** | Normal milestones: raw file loaded (rows × columns), schema validated, each clean step with nothing to fix, feature shapes before/after, every CSV and figure saved (with path), CLI command and arguments. |
| **WARNING** | Recoverable changes to the data, with row count and reason: labels standardised, 17 duplicates dropped, 7,612 repeated-hour rows collapsed, 10 temperatures and 1 rainfall imputed, 18 anomalies flagged, coverage gaps. |
| **ERROR** | Problems that stop the run: missing file, failed schema validation (logged with `exc_info=True` before a clean exit with status 1), or invalid CLI input (a clear one-line message, no traceback). |

`print()` is used only in `traffic_cli.py`, to show the answer to the user. It is never used for progress or status.

## Tests

`python -m pytest -q` (from the repository root) runs **23 automated tests** in `tests/`. They cover: missing or empty input files, schema failures, duplicate removal, keeping the most severe weather for repeated hours, monthly-median imputation, missing-value handling, whole-day holiday labels, checking the target is never modified, feature ranges and balanced quartile classes, every CLI error path (exit code 2, no traceback), CLI logging, interactive mode, and agreement between the model input builder and the training feature set. The tests caught one real edge case: min-max scaling of a column with no variation, now handled.

## Figures and what they show

| Figure | Finding |
|---|---|
| `fig01_hourly_profile_by_day_type` | Weekdays have two commuter peaks, 07:00 (avg 6,184) and 16:00 (6,325), when 90% and 94% of hours exceed 5,500. Weekends and holidays have a single midday plateau (~4,400). |
| `fig02_heatmap_day_hour` | Tuesday to Thursday afternoons are the hottest cells. Friday's PM peak is spread out. The 07:00 peak is equally strong Monday to Friday. |
| `fig03_volume_distribution_quartiles` | Multi-modal: night (~400), shoulder (~2,800) and day (~4,600) modes. The mean describes few real hours, which is why quartile classes are used. |
| `fig04_weather_impact` | Raw weather averages differ by ~900 vehicles, but within weekday 07:00–18:59 most of the gap disappears (5,225–5,654). Snow is the exception: about 8% lower daytime volume. |
| `fig05_temperature_vs_traffic` | Overall r = 0.14. Within comparable hours the relationship is almost flat, so temperature is a weak, confounded driver. |
| `fig06_monthly_congestion_trend` | Monthly volume and the congested share move together: winter dips, a July 2016 dip, the 2014–15 sensor gap, and 2017 as the busiest year. |

## Data decisions (summary)

* Missing values (`handle_missing_values`): rows without the target are dropped. Numeric weather readings are filled with the same year-month median, and categorical weather with the month's most frequent label. The supplied file has no true nulls (logged at INFO); its missing holidays are the text "None", which is standardised.
* One row per hour: the raw file repeats an hour when several weather conditions were observed. The most severe weather is kept so each hour's volume counts once.
* Impossible values (0 K temperature, 9,831 mm/h rain) are imputed with the **median of the same year-month**, calculated in a loop over the affected months.
* `traffic_volume` (the target) is never modified. Suspicious daytime near-zero counts are only flagged (`is_volume_anomaly`).
* The sensor gap from Aug 2014 to Jun 2015 is logged but not imputed.

See `part2_report.pdf` for the methodology and the interpretation of each figure.
