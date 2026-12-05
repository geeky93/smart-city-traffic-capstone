# Part 1: Data Analytics

| Folder / file | Task | How to reproduce |
|---|---|---|
| `sql/01_load_data.sql`, `sql/02_traffic_analysis.sql` | 1.1–1.3 SQLite load and every SQL query (plus SQL cross-checks of Tasks 2–3) | `sqlite3 sql/traffic.db < sql/01_load_data.sql`, or `python sql/run_sql_analysis.py` (loads the CSV, runs every query, writes `sql/results/*.csv` and `sql_results.md`) |
| `sql/traffic.db` | SQLite database with the `traffic` table | open in DB Browser for SQLite |
| `statistics/stats_probability.py` | 2.1–2.2 descriptive statistics and correlation; 3.1–3.2 probabilities, independence, odds ratio | `python statistics/stats_probability.py`, which writes `statistics/results/stats_results.{json,md}` and 3 figures |
| `powerbi/` | 4.1–4.3 Power Query prep, dashboard, KPI cards, slicers | open `Traffic_Intelligence_Dashboard.pbix` in Power BI Desktop; see `powerbi/README.md` |
| `insights_report.md` / `.pdf` | 2-page Data Analytics Insights Report | `python tools/build_reports.py part1` |

Key numbers: P(Congestion) = 0.147 · mean volume 3,260 (SD 1,987) · r(temp, volume) = 0.13 · odds ratio Clear vs Cloudy = 0.735, but 1.006 once adjusted for hour of day · 2017 volume per hour +5.7% vs 2016.
