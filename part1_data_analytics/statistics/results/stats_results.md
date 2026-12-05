# Part 1: statistics and probability results

## Task 2.1 Traffic volume statistics

| Statistic | All rows (n = 48,204) | One row per hour (n = 40,575) |
|---|---|---|
| mean | 3,259.82 | 3,290.65 |
| median | 3,380.0 | 3,427.0 |
| std_sample | 1,986.86 | 1,984.77 |
| variance_sample | 3,947,615.32 | 3,939,323.5 |
| min | 0 | 0 |
| max | 7,280 | 7,280 |
| range | 7,280 | 7,280 |
| q1 | 1,193.0 | 1,248.5 |
| q3 | 4,933.0 | 4,952.0 |
| iqr | 3,740.0 | 3,703.5 |
| coef_of_variation_pct | 61.0 | 60.3 |
| skewness | -0.089 | -0.107 |

## Task 2.2 Correlation: temperature vs traffic volume

- Pearson r = **0.1323** (95% CI [0.1235, 0.1411]), p = 4.71e-187, R² = 0.0175
- Spearman rho = 0.1326
- 10 rows with temp = 0 K excluded (r including them = 0.1303)
- Median within-hour r = 0.115 (correlation inside a single hour of the day)

## Task 3 Probability (congestion = volume > 5,500)

| Quantity | Value |
|---|---|
| n | 48,204 |
| congestion_threshold | 5,500 |
| P(Congestion) | 0.1473 |
| P(Clear) | 0.2778 |
| P(Congestion AND Clear) | 0.0366 |
| P(Clear | Congestion) | 0.2483 |
| P(Congestion | Clear) | 0.1317 |
| P(High Temp) | 0.2438 |
| P(High Temp | Congestion) | 0.263 |
| P(Congestion | High Temp) | 0.1589 |
| P(Congestion) x P(Clear) | 0.0409 |
| independence_gap | -0.0043 |
| lift_congestion_clear | 0.8938 |
| chi2_congestion_vs_clear | 35.92 |
| chi2_p_value | 2.0588343402265796e-09 |
| odds_congestion_clear | 0.1516 |
| odds_congestion_cloudy | 0.2062 |
| odds_ratio_clear_vs_cloudy | 0.7354 |
| odds_ratio_clear_vs_cloudy_adjusted_for_hour | 1.0059 |
| P(Clear | 00-05h) | 0.3207 |
| P(Clear | 07-08h and 16-17h) | 0.2281 |
| P(Congestion | hour 7-8 and 16-17, weekday) | 0.8072 |
| P(Congestion | weekend) | 0.0036 |
| independent (P(A∩B) = P(A)P(B))? | False |
| odds ratio 95% CI | [0.6887, 0.7852] |

## Average traffic and congestion probability by weather

| weather_main   |   hours |   avg_volume |   p_congestion |
|:---------------|--------:|-------------:|---------------:|
| Clouds         |   15164 |       3618.4 |         0.1709 |
| Haze           |    1360 |       3502.1 |         0.1272 |
| Rain           |    5672 |       3317.9 |         0.152  |
| Drizzle        |    1821 |       3290.7 |         0.1543 |
| Smoke          |      20 |       3237.6 |         0.15   |
| Clear          |   13391 |       3055.9 |         0.1317 |
| Snow           |    2876 |       3016.8 |         0.0953 |
| Thunderstorm   |    1034 |       3001.6 |         0.1364 |
| Mist           |    5950 |       2933   |         0.1444 |
| Fog            |     912 |       2703.7 |         0.1667 |
| Squall         |       4 |       2061.8 |         0      |