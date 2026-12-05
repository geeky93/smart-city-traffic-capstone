-- =====================================================================
-- Part 1: SQL-based traffic analysis (SQLite)
-- Each block starts with "-- @query <name>". run_sql_analysis.py runs every
-- block and saves the result to results/<name>.csv. The blocks can also be
-- pasted one at a time into DB Browser for SQLite.
-- =====================================================================


-- ---------------------------------------------------------------------
-- Task 1.1  Verify the load
-- ---------------------------------------------------------------------

-- @query 1_1a_row_and_date_coverage
SELECT COUNT(*)                         AS total_rows,
       COUNT(DISTINCT date_time)        AS distinct_hours,
       COUNT(*) - COUNT(DISTINCT date_time) AS extra_rows_for_repeated_hours,
       MIN(date_time)                   AS first_record,
       MAX(date_time)                   AS last_record
FROM traffic;

-- @query 1_1b_column_profile
SELECT 'holiday'        AS column_name, SUM(holiday IS NULL OR holiday = '') AS blank_values,
       SUM(holiday <> 'None') AS non_default_values FROM traffic
UNION ALL SELECT 'temp',           SUM(temp IS NULL),           SUM(temp = 0)          FROM traffic
UNION ALL SELECT 'rain_1h',        SUM(rain_1h IS NULL),        SUM(rain_1h > 300)     FROM traffic
UNION ALL SELECT 'snow_1h',        SUM(snow_1h IS NULL),        SUM(snow_1h > 0)       FROM traffic
UNION ALL SELECT 'clouds_all',     SUM(clouds_all IS NULL),     SUM(clouds_all > 100)  FROM traffic
UNION ALL SELECT 'weather_main',   SUM(weather_main IS NULL),   COUNT(DISTINCT weather_main) FROM traffic
UNION ALL SELECT 'date_time',      SUM(date_time IS NULL),      SUM(datetime(date_time) IS NULL) FROM traffic
UNION ALL SELECT 'traffic_volume', SUM(traffic_volume IS NULL), SUM(traffic_volume < 0) FROM traffic;
-- non_default_values = holidays labelled | temp = 0 K | rain > 300 mm/h | hours with snow |
--                      clouds > 100% | distinct weather_main | unparseable datetimes | negative volumes

-- @query 1_1c_sample_rows
SELECT * FROM traffic ORDER BY date_time LIMIT 5;


-- ---------------------------------------------------------------------
-- Task 1.2  Annual traffic trends 2012-2017
-- The CSV repeats an hour when more than one weather condition was
-- observed (same traffic_volume on each copy). A naive SUM therefore
-- double-counts those hours, so both the raw and the de-duplicated totals
-- are shown. Coverage differs a lot between years (2012 starts on 2 Oct, and
-- there is a sensor gap from Aug 2014 to Jun 2015), so the average volume
-- per recorded hour is the fair like-for-like comparison.
-- ---------------------------------------------------------------------

-- @query 1_2a_yearly_traffic
WITH hourly AS (               -- one row per distinct hour
    SELECT date_time, MAX(traffic_volume) AS traffic_volume
    FROM traffic GROUP BY date_time
),
raw_year AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           COUNT(*)            AS raw_rows,
           SUM(traffic_volume) AS raw_total_volume
    FROM traffic GROUP BY year
),
dedup_year AS (
    SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
           COUNT(*)                         AS hours_recorded,
           COUNT(DISTINCT date(date_time))  AS days_recorded,
           SUM(traffic_volume)              AS total_volume,
           ROUND(AVG(traffic_volume), 1)    AS avg_volume_per_hour
    FROM hourly GROUP BY year
)
SELECT r.year,
       r.raw_rows,
       r.raw_total_volume,
       r.raw_total_volume - LAG(r.raw_total_volume) OVER (ORDER BY r.year)            AS raw_total_change,
       ROUND(100.0 * (r.raw_total_volume - LAG(r.raw_total_volume) OVER (ORDER BY r.year))
             / LAG(r.raw_total_volume) OVER (ORDER BY r.year), 1)                     AS raw_total_change_pct,
       d.hours_recorded,
       d.days_recorded,
       ROUND(100.0 * d.hours_recorded /
             ((julianday((r.year + 1) || '-01-01') - julianday(r.year || '-01-01')) * 24), 1) AS pct_of_year_covered,
       d.total_volume                                                                  AS dedup_total_volume,
       d.total_volume - LAG(d.total_volume) OVER (ORDER BY r.year)                     AS dedup_total_change,
       ROUND(100.0 * (d.total_volume - LAG(d.total_volume) OVER (ORDER BY r.year))
             / LAG(d.total_volume) OVER (ORDER BY r.year), 1)                          AS dedup_total_change_pct,
       d.avg_volume_per_hour,
       ROUND(d.avg_volume_per_hour - LAG(d.avg_volume_per_hour) OVER (ORDER BY r.year), 1) AS avg_hourly_change,
       ROUND(100.0 * (d.avg_volume_per_hour - LAG(d.avg_volume_per_hour) OVER (ORDER BY r.year))
             / LAG(d.avg_volume_per_hour) OVER (ORDER BY r.year), 2)                   AS avg_hourly_change_pct,
       CASE WHEN r.raw_total_volume > LAG(r.raw_total_volume) OVER (ORDER BY r.year) THEN 'Increase'
            WHEN r.raw_total_volume < LAG(r.raw_total_volume) OVER (ORDER BY r.year) THEN 'Decrease'
            ELSE '-' END                                                               AS total_direction
FROM raw_year r JOIN dedup_year d USING (year)
WHERE r.year BETWEEN 2012 AND 2017
ORDER BY r.year;

-- @query 1_2b_monthly_coverage_gap
-- Shows the sensor gap behind the 2014/2015 dip
SELECT strftime('%Y-%m', date_time) AS month,
       COUNT(DISTINCT date_time)    AS hours_recorded
FROM traffic
WHERE date_time BETWEEN '2014-05-01' AND '2015-08-01'
GROUP BY month ORDER BY month;

-- @query 1_2c_full_year_weekday_profile
-- Like-for-like comparison of the two complete years (2016 vs 2017)
WITH hourly AS (SELECT date_time, MAX(traffic_volume) AS v FROM traffic GROUP BY date_time)
SELECT CAST(strftime('%Y', date_time) AS INTEGER) AS year,
       CASE WHEN strftime('%w', date_time) IN ('0','6') THEN 'Weekend' ELSE 'Weekday' END AS day_type,
       ROUND(AVG(v), 1) AS avg_volume_per_hour,
       ROUND(AVG(CASE WHEN CAST(strftime('%H', date_time) AS INTEGER) IN (7,8,16,17) THEN v END), 1) AS avg_peak_hour_volume
FROM hourly
WHERE strftime('%Y', date_time) IN ('2016','2017')
GROUP BY year, day_type ORDER BY day_type, year;


-- ---------------------------------------------------------------------
-- Task 1.3  Temperature around New Year's Day and Labor Day (2015-2017)
-- Only the 00:00 record of a holiday carries the label, so the holiday
-- date is found first and every hour of that date is then joined back.
-- The federal holiday is observed on Mon 2 Jan 2017 (1 Jan was a Sunday).
-- ---------------------------------------------------------------------

-- @query 1_3a_holiday_temperature
WITH holiday_dates AS (
    SELECT DISTINCT holiday, date(date_time) AS hdate
    FROM traffic
    WHERE holiday IN ('New Years Day', 'Labor Day')
      AND strftime('%Y', date_time) IN ('2015', '2016', '2017')
),
hourly AS (
    SELECT date_time, AVG(temp) AS temp, MAX(traffic_volume) AS traffic_volume
    FROM traffic WHERE temp > 0 GROUP BY date_time
),
day_stats AS (
    SELECT h.holiday, h.hdate,
           CAST(strftime('%Y', h.hdate) AS INTEGER) AS year,
           COUNT(*)                          AS hours_recorded,
           ROUND(AVG(x.temp), 2)             AS avg_temp_k,
           ROUND(AVG(x.temp) - 273.15, 1)    AS avg_temp_c,
           ROUND(MIN(x.temp) - 273.15, 1)    AS min_temp_c,
           ROUND(MAX(x.temp) - 273.15, 1)    AS max_temp_c,
           ROUND(AVG(x.traffic_volume), 0)   AS avg_traffic_volume
    FROM holiday_dates h JOIN hourly x ON date(x.date_time) = h.hdate
    GROUP BY h.holiday, h.hdate
)
SELECT holiday, year, hdate AS holiday_date, hours_recorded,
       avg_temp_k, avg_temp_c, min_temp_c, max_temp_c,
       ROUND(avg_temp_c - LAG(avg_temp_c) OVER (PARTITION BY holiday ORDER BY year), 1) AS yoy_change_avg_temp_c,
       avg_traffic_volume
FROM day_stats
ORDER BY holiday, year;

-- @query 1_3b_new_year_2015_check
-- New Year's Day 2015 falls inside the Aug-2014 to Jun-2015 sensor gap
SELECT '2014-12-15 to 2015-01-15' AS window, COUNT(*) AS rows_found
FROM traffic WHERE date_time BETWEEN '2014-12-15' AND '2015-01-15';

-- @query 1_3c_holiday_vs_normal_traffic
-- Is the holiday itself (not the temperature) what drives traffic?
-- Compare each holiday with the average of the same weekday in the same
-- month that year (excluding the holiday).
WITH hourly AS (
    SELECT date_time, AVG(temp) AS temp, MAX(traffic_volume) AS v FROM traffic GROUP BY date_time
),
holiday_dates AS (
    SELECT DISTINCT holiday, date(date_time) AS hdate FROM traffic
    WHERE holiday IN ('New Years Day', 'Labor Day')
      AND strftime('%Y', date_time) IN ('2015','2016','2017')
)
SELECT h.holiday, h.hdate,
       ROUND((SELECT AVG(v) FROM hourly WHERE date(date_time) = h.hdate), 0) AS holiday_avg_volume,
       ROUND((SELECT AVG(v) FROM hourly
              WHERE strftime('%w', date_time) = strftime('%w', h.hdate)
                AND strftime('%Y-%m', date_time) = strftime('%Y-%m', h.hdate)
                AND date(date_time) <> h.hdate), 0)                          AS same_weekday_month_avg_volume,
       ROUND((SELECT AVG(temp) - 273.15 FROM hourly
              WHERE strftime('%w', date_time) = strftime('%w', h.hdate)
                AND strftime('%Y-%m', date_time) = strftime('%Y-%m', h.hdate)
                AND date(date_time) <> h.hdate AND temp > 0), 1)              AS same_weekday_month_avg_temp_c
FROM holiday_dates h ORDER BY h.holiday, h.hdate;


-- ---------------------------------------------------------------------
-- Task 2 (SQL cross-check of the Python statistics)
-- ---------------------------------------------------------------------

-- @query 2_1_descriptive_stats
WITH s AS (
    SELECT AVG(traffic_volume) AS mean_v,
           AVG(traffic_volume * traffic_volume) - AVG(traffic_volume) * AVG(traffic_volume) AS pop_var,
           COUNT(*) AS n, MIN(traffic_volume) AS min_v, MAX(traffic_volume) AS max_v
    FROM traffic
),
ordered AS (
    SELECT traffic_volume, ROW_NUMBER() OVER (ORDER BY traffic_volume) AS rn, COUNT(*) OVER () AS n
    FROM traffic
)
SELECT n,
       ROUND(mean_v, 2)                       AS mean,
       (SELECT AVG(traffic_volume) FROM ordered
         WHERE rn IN ((n + 1) / 2, (n + 2) / 2)) AS median,
       ROUND(pop_var * n / (n - 1), 2)        AS sample_variance,
       ROUND(sqrt(pop_var * n / (n - 1)), 2)  AS sample_std_dev,
       min_v AS minimum, max_v AS maximum, max_v - min_v AS range
FROM s;

-- @query 2_2_correlation_temp_volume
-- Pearson r, excluding the 10 impossible 0 K readings
WITH x AS (SELECT temp, traffic_volume AS v FROM traffic WHERE temp > 0)
SELECT COUNT(*) AS n,
       ROUND((AVG(temp * v) - AVG(temp) * AVG(v)) /
             (sqrt(AVG(temp * temp) - AVG(temp) * AVG(temp)) * sqrt(AVG(v * v) - AVG(v) * AVG(v))), 4) AS pearson_r
FROM x;


-- ---------------------------------------------------------------------
-- Task 3  Probability and congestion (congestion = traffic_volume > 5500)
-- ---------------------------------------------------------------------

-- @query 3_probabilities
WITH f AS (
    SELECT (traffic_volume > 5500)          AS cong,
           (weather_main = 'Clear')         AS clear,
           (weather_main = 'Clouds')        AS cloudy,
           (temp > 292)                     AS hot
    FROM traffic
),
c AS (
    SELECT COUNT(*) AS n,
           SUM(cong) AS n_cong, SUM(clear) AS n_clear, SUM(cong * clear) AS n_cong_clear,
           SUM(cong * hot) AS n_cong_hot, SUM(hot) AS n_hot,
           SUM(cloudy) AS n_cloudy, SUM(cong * cloudy) AS n_cong_cloudy
    FROM f
)
SELECT n, n_cong, n_clear, n_cong_clear,
       ROUND(1.0 * n_cong / n, 4)                          AS p_congestion,
       ROUND(1.0 * n_clear / n, 4)                         AS p_clear,
       ROUND(1.0 * n_cong_clear / n, 4)                    AS p_congestion_and_clear,
       ROUND(1.0 * n_cong / n * n_clear / n, 4)            AS p_cong_times_p_clear,
       ROUND(1.0 * n_cong_clear / n_cong, 4)               AS p_clear_given_congestion,
       ROUND(1.0 * n_cong_hot / n_cong, 4)                 AS p_hightemp_given_congestion,
       ROUND(1.0 * n_hot / n, 4)                           AS p_hightemp,
       ROUND((1.0 * n_cong_clear / (n_clear - n_cong_clear)) /
             (1.0 * n_cong_cloudy / (n_cloudy - n_cong_cloudy)), 4) AS odds_ratio_clear_vs_cloudy
FROM c;

-- @query 3_congestion_by_weather
SELECT weather_main,
       COUNT(*) AS hours,
       SUM(traffic_volume > 5500) AS congested_hours,
       ROUND(1.0 * SUM(traffic_volume > 5500) / COUNT(*), 4) AS p_congestion_given_weather,
       ROUND(AVG(traffic_volume), 1) AS avg_volume
FROM traffic GROUP BY weather_main ORDER BY avg_volume DESC;

-- @query 3_congestion_by_hour
SELECT CAST(strftime('%H', date_time) AS INTEGER) AS hour,
       ROUND(1.0 * SUM(traffic_volume > 5500) / COUNT(*), 4) AS p_congestion_given_hour,
       ROUND(AVG(traffic_volume), 0) AS avg_volume
FROM traffic GROUP BY hour ORDER BY hour;
