# Part 2: Reproducible Traffic Analytics Pipeline

<p class="subtitle">Smart City Traffic Intelligence capstone · Methodology and findings · Han Song · NUS SoC AI, ML and Data Science</p>

## Methodology

**Pipeline design.** `pipeline.py` is the single entry point. It runs five stages in order: **load → validate → clean → features → figures**. Feature engineering (`feature_engineering.py`) and plotting (`visualizations.py`) live in separate modules. Each module only calls `logging.getLogger(__name__)`. Handlers (console and `pipeline.log`) are configured once, in `pipeline.py`, with the format `timestamp | level | module | function | message`. `--debug` switches on DEBUG-level intermediate values. If a run fails, the problem is logged as an ERROR with the traceback (`exc_info=True`) and the run exits with status 1. Custom exceptions (`DataLoadError`, `SchemaValidationError`) separate input problems from processing bugs. Loading uses `try/except` with specific exception types, never a bare `except`.

**Cleaning decisions.** Every step logs its own message, and every changed row is logged as a WARNING with a count and a reason.

| Step | Finding (raw file: 48,204 rows × 9 columns) | Action |
|---|---|---|
| Schema | All 9 expected columns present, numeric types valid | Validated *before* any processing |
| Inconsistent labels | 1,730 descriptions differ only by case (`Sky is Clear`, `SQUALLS`) | Lower-cased, so 38 labels become 37 |
| Date/time | All values parse as `YYYY-MM-DD HH:MM:SS` | Parsed and sorted; unparseable rows would be dropped |
| Missing values | No true nulls in the file (missing holidays are the text "None") | Explicit step: target rows dropped, numeric weather by monthly median, categorical by monthly mode |
| Exact duplicates | 17 rows | Dropped |
| Holiday labels | Only the 00:00 record of a holiday is labelled | Label applied to the whole day (+1,348 rows, loop over 53 dates) |
| Repeated hours | 7,612 extra rows: one hour logged under several weather types | Collapsed to one row per hour, keeping the most severe weather |
| Impossible temperature | 10 readings of 0 K | Imputed with the median **for that year-month** (loop over months) |
| Impossible rainfall | 1 reading of 9,831 mm/h (world record ≈ 305 mm/h) | Imputed with that month's median |
| Volume anomalies | 18 daytime hours with < 100 vehicles (sensor outages/closures) | Flagged, not deleted: the target is never imputed |
| Coverage | 22.8% of hours missing, incl. a 308-day gap (Aug 2014 to Jun 2015) | Logged; deliberately not imputed |

Result: **40,575 clean hourly rows × 11 columns** (`output/traffic_clean.csv`).

**Feature engineering (40,575 × 52).** Shape before and after is logged at INFO, and intermediate values at DEBUG. *Time:* hour, day of week, month, weekend, holiday, rush hour, time-of-day band. *Cyclical:* sin/cos of hour, weekday and month, so that 23:00 sits next to 00:00. *Weather:* 10 one-hot columns (Smoke/Squall grouped as `Other`, < 25 h each), a 0–4 severity score, and precipitation, low-visibility, severe-weather and freezing flags. *Scaled:* z-score temperature, min-max cloud cover, and log1p + min-max rain/snow. *Target:* `congestion_category` from the data-driven **quartiles** of traffic volume (Q1 = 1,248, median = 3,427, Q3 = 4,952; DEBUG-logged), giving four balanced classes: Low, Medium, High, Severe. `is_congested` keeps the Part 1 definition (> 5,500).

**Mini application.** `cli_app/traffic_cli.py` offers six commands: `lookup`, `day`, `peaks`, `compare`, `best-time` and `summary`. It logs each invocation and its arguments at INFO in `cli_app.log`. Bad input (for example `2017-13-45`, an unknown weather type or an hour above 23) produces one clear ERROR line and exit code 2, with no traceback. `print()` is used only for the answer itself. An `interactive` menu guides users who prefer prompts with defaults, and `--help` lists worked examples. `sample_session.txt` shows twelve example calls. **Quality:** 23 pytest tests cover every cleaning step, the features and the CLI error paths, and `FEATURE_DICTIONARY.md` documents all 52 columns.

<div class="pagebreak"></div>

## Findings from the visualisations

![](figures/fig01_hourly_profile_by_day_type.png){width=80%}

1. **Demand by hour (fig 1).** Weekdays have two sharp commuter peaks: **07:00 (avg 6,184)** and **16:00 (6,325)**, when **90% and 94% of hours exceed 5,500 vehicles**. Weekends have no peaks, only a midday plateau of about 4,400. Holidays look like weekends.
2. **Day × hour heatmap (fig 2).** Tuesday to Thursday afternoons are the most intense cells. Friday's PM peak is spread out, and the 07:00 peak is equally strong Monday to Friday.
3. **Distribution (fig 3).** Volume is multi-modal: a night mode (~400), a shoulder mode (~2,800) and a daytime mode (~4,600). The mean (3,291) therefore describes almost no real hour. Quartile classes suit it better than a single average.
4. **Weather (fig 4).** Raw averages suggest a ~900-vehicle gap between weather types. Within weekday 07:00–18:59 the gap mostly disappears (5,225 to 5,654), because clear and misty skies are logged more often at night. **Snow is the exception**: about 8% lower daytime volume (4,877 vs 5,308 for Clear).
5. **Temperature (fig 5).** Overall r = 0.14. Within comparable hours the relationship is close to flat, rising only slightly in warm weather. Temperature is a weak, confounded driver.
6. **Trend (fig 6).** Monthly volume and the share of congested hours move together. There are seasonal dips in mid-winter and a sharp dip in July 2016. 2017 has the highest sustained levels.

**Implications.** Congestion is a predictable weekday time-of-day problem. Snow is the only weather type with a clear daytime effect. Both points feed directly into the Part 3 feature set and the travel-time recommender.

**Reproduce:** `python part2_python/pipeline.py` (add `--debug` for intermediate values). See `README.md` for details.
