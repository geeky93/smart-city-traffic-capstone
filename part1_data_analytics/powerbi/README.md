# Power BI Traffic Intelligence Dashboard (Part 1, Task 4)

| File | Content |
|---|---|
| `Traffic_Intelligence_Dashboard.pbix` | The dashboard (Power BI Desktop). Open it and use **Transform data → Data source settings** to point to your copy of the CSV. |
| `power_query_traffic.m` | The Power Query (M) script used in the report: Advanced Editor → paste |
| `dax_measures.dax` | DAX measures used by the KPI cards |
| `screenshots/01_power_query_column_quality.jpg` | Power Query column quality/distribution profile (entire dataset) |
| `screenshots/02_dashboard_overview.jpg` | Full dashboard, no filters |
| `screenshots/03_dashboard_filtered_high_traffic.jpg` | Same page with the Traffic Category slicer set to **High** (shows that the slicers work) |

![Dashboard](screenshots/02_dashboard_overview.jpg)

## 4.1 Data quality and preparation (Power Query)

| Check | Result |
|---|---|
| Rows × columns | **48,204 rows × 9 columns** as imported; 17 columns after the derived columns below |
| Missing values | `holiday`: 48,143 rows hold the text `None` (99.9%), converted to null. Only 61 rows carry a holiday name. `temp`: 10 impossible 0 K readings converted to null (< 1%). No other column has nulls or errors (column-quality profile on the **entire** dataset). |
| Data types | `date_time` arrives as text, so it is set to Date/Time. Power BI auto-detected `rain_1h` as a **whole number**, which would truncate rainfall decimals, so it is set to Decimal. `temp`, `snow_1h` are Decimal; `clouds_all`, `traffic_volume` are Whole number; the remaining columns are Text. |
| Inconsistent text | `weather_description` lower-cased (merges `Sky is Clear` / `sky is clear` and `SQUALLS`) |
| Derived columns | `Date`, `Year`, **`Hour`** (from DateTime), `Day Name`, `Day Type`, **`Temperature (C)`** = temp − 273.15, **`Traffic Category`** (< 4,500 Low · 4,500–5,500 Medium · > 5,500 High), `Traffic Category Order` (sort key, so slicers list Low → Medium → High) |

## 4.2 Dashboard answers

**A. Daily trends (2015–2017).** Mean of daily averages: 2015 = 3,233 (data starts on 11 Jun 2015, after the sensor gap), 2016 = 3,199, 2017 = **3,348** (the highest). The line shows a strong weekly rhythm with weekend dips, holiday troughs and one extreme outlier, 23 Jul 2016 (daily average 193; likely a road closure or sensor outage).

**B. Hourly pattern (2017).** Traffic peaks at **16:00 (5,798 vehicles/h)**, with a secondary morning peak at **07:00 (4,880)**, and bottoms out at **03:00 (382)**.

**C. Weather impact.** Highest average: **Clouds (3,618)**. Lowest: **Squall (2,062, only 4 hours)**. **Difference: 1,557 vehicles/h** (the `Weather Avg Gap` card). Excluding the two rare categories (Squall, Smoke), the lowest is Fog (2,704) and the gap is 915. Part 1's probability analysis shows most of this gap reflects *when* each weather type is logged (clear and misty skies at night), not the weather itself.

**D. Temperature vs traffic.** There is only a weak visible relationship (Pearson r = 0.13). Higher average traffic occurs at **20–35 °C** (25–30 °C: 4,404; 30–35 °C: 4,781), i.e. summer daytime hours. Notable outliers: a dense band of 300–800 vehicles/h at every temperature (night hours), near-zero daytime volumes at mild temperatures (sensor outages and closures, e.g. Jul 2016), very cold hours below −25 °C with low traffic, and the 10 readings of 0 K (−273 °C), which were removed in Power Query.

## 4.3 KPI cards and slicers

KPIs: **Total Hours Analysed 48,204** (rows; 40,575 distinct hours, because some hours are repeated with different weather), **Average Traffic Volume 3,260**, **Average Temperature 8.1 °C**, plus **Congestion Rate 14.73%** (share of hours above 5,500, which equals P(Congestion) from Task 3). Slicers: **Hour** range (0–23), **weather_main** (dropdown), **Traffic Category** (dropdown). The filtered screenshot shows *High* selected: 7,100 hours, which matches the SQL count of congested hours exactly.
