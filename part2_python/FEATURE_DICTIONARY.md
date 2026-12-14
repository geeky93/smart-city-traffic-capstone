# Feature dictionary: `output/traffic_features.csv`

40,575 rows (one per hour) × 52 columns. Produced by `pipeline.py` → `feature_engineering.build_features()`. Part 3 models use the 30-feature subset listed in `part3_machine_learning/src/common.py` (`FEATURES`).

| Column | Group | Type | Meaning |
|---|---|---|---|
| `holiday` | Source | str | US federal / state holiday name, or "None"; label spread from 00:00 to the whole day |
| `temp` | Source | float64 | Temperature in Kelvin (0 K faults imputed with the monthly median) |
| `rain_1h` | Source | float64 | Rain in the hour, mm (9,831 mm fault imputed) |
| `snow_1h` | Source | float64 | Snow in the hour, mm |
| `clouds_all` | Source | int64 | Cloud cover, % |
| `weather_main` | Source | str | Weather category (most severe kept when an hour had several) |
| `weather_description` | Source | str | Detailed weather text, lower-cased to merge duplicate labels |
| `date_time` | Source | str | Hour start, local time (one row per hour) |
| `traffic_volume` | Target | int64 | Westbound vehicles in the hour (never modified) |
| `is_holiday` | Cleaning | int64 | 1 if the date is a holiday |
| `is_volume_anomaly` | Cleaning | int64 | 1 = daytime hour with < 100 vehicles (likely outage/closure); excluded from ML training |
| `date` | Time | str | Calendar date |
| `year` | Time | int64 | Year |
| `month` | Time | int64 | Month 1-12 |
| `day_of_year` | Time | int64 | Day of year 1-366 |
| `hour` | Time | int64 | Hour of day 0-23 |
| `day_of_week` | Time | int64 | Day of week, Monday = 0 |
| `day_name` | Time | str | Day name |
| `is_weekend` | Time | int64 | 1 on Saturday/Sunday |
| `day_type` | Time | str | Weekday / Weekend / Holiday |
| `is_rush_hour` | Time | int64 | 1 on non-holiday weekdays at 06-08 and 15-17 |
| `time_of_day` | Time | str | Night / AM Peak / Midday / PM Peak / Evening / Late Evening |
| `hour_sin` | Cyclical | float64 | sin(2π·hour/24): 23:00 sits next to 00:00 |
| `hour_cos` | Cyclical | float64 | cos(2π·hour/24) |
| `day_of_week_sin` | Cyclical | float64 | sin(2π·day/7) |
| `day_of_week_cos` | Cyclical | float64 | cos(2π·day/7) |
| `month_sin` | Cyclical | float64 | sin(2π·(month−1)/12) |
| `month_cos` | Cyclical | float64 | cos(2π·(month−1)/12) |
| `temp_c` | Weather | float64 | Temperature in °C (= temp − 273.15) |
| `weather_severity` | Weather | int64 | Ordinal 0-4: Clear 0, Clouds 1, Haze/Mist/Smoke/Drizzle 2, Fog/Rain 3, Snow/Thunderstorm/Squall 4 |
| `is_precipitation` | Weather | int64 | 1 if rain/drizzle/snow/storm or any rain/snow recorded |
| `is_low_visibility` | Weather | int64 | 1 for Mist, Fog, Haze, Smoke |
| `is_severe_weather` | Weather | int64 | 1 for Thunderstorm, Snow, Squall |
| `is_freezing` | Weather | int64 | 1 if temp_c ≤ 0 |
| `temp_band` | Weather | str | Temperature band label (< -10C ... > 25C) |
| `wx_Clear` | Weather one-hot | int64 | 1 if weather_main is Clear |
| `wx_Clouds` | Weather one-hot | int64 | 1 if weather_main is Clouds |
| `wx_Drizzle` | Weather one-hot | int64 | 1 if weather_main is Drizzle |
| `wx_Fog` | Weather one-hot | int64 | 1 if weather_main is Fog |
| `wx_Haze` | Weather one-hot | int64 | 1 if weather_main is Haze |
| `wx_Mist` | Weather one-hot | int64 | 1 if weather_main is Mist |
| `wx_Other` | Weather one-hot | int64 | 1 if weather_main is Other (Smoke or Squall, < 25 hours each) |
| `wx_Rain` | Weather one-hot | int64 | 1 if weather_main is Rain |
| `wx_Snow` | Weather one-hot | int64 | 1 if weather_main is Snow |
| `wx_Thunderstorm` | Weather one-hot | int64 | 1 if weather_main is Thunderstorm |
| `temp_c_z` | Scaled | float64 | z-score of temp_c (mean 0, sd 1) |
| `clouds_minmax` | Scaled | float64 | clouds_all scaled to 0-1 |
| `rain_1h_log_minmax` | Scaled | float64 | log1p(rain) scaled to 0-1 (skewed values compressed) |
| `snow_1h_log_minmax` | Scaled | float64 | log1p(snow) scaled to 0-1 |
| `congestion_category` | Target | str | Quartile class of traffic_volume: Low ≤ 1,248 < Medium ≤ 3,427 < High ≤ 4,952 < Severe |
| `congestion_level` | Target | int64 | congestion_category as 0-3 |
| `is_congested` | Target | int64 | 1 if traffic_volume > 5,500 (Part 1 definition) |

Scaling parameters and quartile thresholds are logged at DEBUG level (see `pipeline_debug_sample.log`). Part 3 refits its own scalers on training data only, so the 2018 test period never leaks into scaling.
