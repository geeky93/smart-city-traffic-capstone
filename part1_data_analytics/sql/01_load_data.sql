-- =====================================================================
-- Task 1.1  Load the Metro Interstate Traffic Volume CSV into SQLite
-- =====================================================================
-- Option A (sqlite3 command-line shell), run from this folder:
--     sqlite3 traffic.db < 01_load_data.sql
-- Option B (no sqlite3 shell installed):
--     python run_sql_analysis.py     (creates the same table with Python's sqlite3)
--
-- The raw file is comma-delimited with a header row. Missing holidays are
-- stored as the literal text 'None' in the source file, and they are kept as-is.

DROP TABLE IF EXISTS traffic;

CREATE TABLE traffic (
    holiday              TEXT,
    temp                 REAL,     -- Kelvin
    rain_1h              REAL,     -- mm of rain in the hour
    snow_1h              REAL,     -- mm of snow in the hour
    clouds_all           INTEGER,  -- % cloud cover
    weather_main         TEXT,
    weather_description  TEXT,
    date_time            TEXT,     -- 'YYYY-MM-DD HH:MM:SS' (local time)
    traffic_volume       INTEGER   -- westbound I-94 hourly vehicle count (ATR station 301)
);

.mode csv
.import --skip 1 ../../data/raw/Metro_Interstate_Traffic_Volume.csv traffic

CREATE INDEX IF NOT EXISTS idx_traffic_dt ON traffic(date_time);
