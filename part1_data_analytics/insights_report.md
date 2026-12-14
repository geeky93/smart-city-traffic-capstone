# Part 1: Data Analytics Insights Report

<p class="subtitle">Smart City Traffic Intelligence capstone · For the Smart City Mobility team · Han Song · NUS SoC AI, ML and Data Science<br>Data: 48,204 hourly records, westbound I-94 (MnDOT station 301), 2 Oct 2012 to 30 Sep 2018 · Tools: SQLite, Python (pandas/SciPy), Power BI</p>

## Headline findings

1. **Congestion is a weekday-peak problem, not a weather problem.** 14.7% of hours exceed 5,500 vehicles. On weekdays at 07:00–08:00 and 16:00–17:00, **81% of hours are congested**, compared with **0.4% of weekend hours**.
2. **Traffic is stable year to year once coverage is accounted for.** Raw yearly totals swing from −44% to +243%, but these swings come from missing data, not demand. Like-for-like, 2017 was the busiest year: +5.7% per hour vs 2016.
3. **Weather and temperature effects are small and largely confounded by time of day.** Temperature explains under 2% of the variance in volume (r = 0.13). The apparent "clear-weather discount" on congestion disappears once hour of day is controlled for.

## 1. SQL: annual trends and holiday temperatures

| Year | Rows | Raw total | Change | Hours recorded (% of year) | Avg volume / hour | Change |
|---|---|---|---|---|---|---|
| 2012 | 2,559 | 8.21 M | n/a | 2,103 (24%) | 3,227 | n/a |
| 2013 | 8,573 | 28.18 M | **+243%** | 7,294 (83%) | 3,310 | +2.6% |
| 2014 | 4,839 | 15.73 M | **−44%** | 4,501 (51%) | 3,270 | −1.2% |
| 2015 | 4,373 | 14.18 M | −10% | 3,593 (41%) | 3,258 | −0.4% |
| 2016 | 9,306 | 29.49 M | +108% | 7,838 (89%) | 3,194 | −2.0% |
| 2017 | 10,605 | 35.43 M | +20% | 8,713 (99.5%) | **3,377** | **+5.7%** |

* **Observation 1: totals reflect coverage, not demand.** Increases in 2013, 2016 and 2017 and decreases in 2014 and 2015 track the number of hours recorded. The sensor was offline from **Aug 2014 to Jun 2015** (a 308-day gap), and 2012 starts in October. Totals are also inflated by ~18% because 7,629 rows repeat an hour that was logged with several weather types.
* **Observation 2: real growth in 2017.** Comparing the two complete years, weekday volume per hour rose **5.1%** (3,450 → 3,627), peak-hour volume rose 3.2% (5,810 → 5,996), and weekend volume rose 8.0%. Demand growth is concentrated outside the peak, which already runs near capacity.
* **Holiday temperatures.** Labor Day: 22.2 °C (2015), 21.9 °C (2016, −0.3), 18.1 °C (2017, **−3.8 °C**). New Year's Day: **no 2015 data** (inside the sensor gap); −6.1 °C in 2016; −1.3 °C on the observed holiday, Mon 2 Jan 2017 (**+4.8 °C**). These changes do not appear relevant to traffic. Every holiday ran **33–48% below** a normal same-weekday day in the same month, whatever the temperature, and the warmest Labor Day (2015) did not have the lowest traffic. The holiday itself drives traffic, not the weather.

## 2. Statistics and correlation

| Mean | Median | Std dev | Variance | Range (min to max) | IQR | Coef. of variation |
|---|---|---|---|---|---|---|
| 3,260 | 3,380 | 1,987 | 3.95 M | 7,280 (0 to 7,280) | 3,740 | 61% |

Variability is very high: the standard deviation is 61% of the mean. The distribution is **multi-modal** (night ≈ 400, shoulder ≈ 2,800, day ≈ 4,600), so the mean describes few real hours, and planning should use time-specific profiles. The mean sits slightly below the median (skew −0.09), pulled down by the many quiet night hours. The range from 0 to 7,280 includes sensor outages.

**Temperature vs volume:** Pearson **r = 0.132** (95% CI 0.124–0.141; Spearman 0.133). The relationship is **positive but weak**: temperature explains only **1.75%** of the variance. **Correlation is not causation.** Warm hours coincide with afternoons, summer and daytime commuting, so time of day and season drive both variables (confounding). The relationship holds within each hour of the day but stays small (median within-hour r = 0.12). The 0 K sensor faults also show how data errors can distort a correlation.

## 3. Probability (congestion = volume > 5,500)

| P(Congestion) | P(Clear) | P(Cong ∩ Clear) | P(Clear \| Cong) | P(High temp \| Cong) | P(Cong) × P(Clear) | Odds ratio, Clear vs Cloudy |
|---|---|---|---|---|---|---|
| 0.147 | 0.278 | 0.037 | 0.248 | 0.263 (vs 0.244 overall) | 0.041 | **0.735** (95% CI 0.69–0.79) |

* **Independence test:** P(C ∩ Clear) = 0.037 ≠ P(C) × P(Clear) = 0.041, and χ² = 35.9 (p < 0.001), so the events are **not strictly independent**. Clear hours are congested slightly less often than independence would predict (lift 0.89). Clear hours have **26% lower odds** of congestion than cloudy hours.
* **But the effect is explained by time of day.** Clear skies are logged mostly at night (32% of 00:00–05:00 hours, against 23% of peak hours). The Mantel–Haenszel odds ratio adjusted for hour is **1.006**, i.e. no weather effect at the same hour. High temperature gives only a small uplift in congestion (0.263 vs 0.244).
* **Conclusion:** at the level of these categories, weather has little bearing on congestion. **When** people travel is what matters.

## 4. Power BI dashboard

![](powerbi/screenshots/02_dashboard_overview.jpg){width=92%}

The data was prepared in Power Query (48,204 × 9 → 17 columns): "None" holidays and 0 K temperatures were set to null, rainfall's auto-detected integer type was corrected, and Hour, °C and Traffic Category were added. **Daily averages:** 2015 = 3,233, 2016 = 3,199, 2017 = 3,348, with a clear weekly cycle and an outlier on 23 Jul 2016 (avg 193, likely a closure). **Hourly (2017):** peak 16:00 (5,798), secondary peak 07:00 (4,880), low 03:00 (382). **Weather:** highest Clouds (3,618), lowest Squall (2,062; 4 hours), **gap 1,557** (915 excluding rare types). **Temperature:** weak relationship. Higher traffic at 20–35 °C (summer daytime). Outliers are night-time low counts, sensor outages and 0 K readings.

## Implications for the mobility team

* **Target the peaks.** Ramp metering, incident response and messaging should focus on weekday 06:00–09:00 and 15:00–18:00. That is where 81% of hours are congested and where 2017 growth will hit capacity first.
* **Promote off-peak travel.** Moving trips to 10:00–14:00 avoids most congestion (Part 3 recommender: about 21% fewer vehicles than at 15:00).
* **Fix the data foundation before trend reporting.** Report averages per recorded hour, de-duplicate repeated hours, flag sensor outages and close coverage gaps. Otherwise year-on-year KPIs will mislead decision-makers.
* **Do not plan on weather.** Average weather effects are small. Snow is the exception in Part 2 and Part 3 (about −8% daytime volume, and the largest model errors), so it deserves dedicated handling.
