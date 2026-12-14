"""Feature engineering for the traffic dataset (Part 2, Task 2).

build_features(clean_df) returns a model-ready table with:
    time features      hour, day_of_week, month, year, weekend/holiday/rush-hour flags, time_of_day
    cyclical encodings sin/cos of hour, day of week and month
    weather features   one-hot weather_main, severity score, precipitation / low-visibility /
                       severe-weather flags, temperature in Celsius
    scaled numerics    z-score temperature, min-max clouds, log + min-max rain and snow
    targets            congestion_category (data-driven quartiles of traffic_volume),
                       is_congested (> 5,500 vehicles, the Part 1 definition)

This module never configures logging handlers. It only uses its own logger.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SEVERITY = {
    "Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Drizzle": 2,
    "Fog": 3, "Rain": 3, "Snow": 4, "Thunderstorm": 4, "Squall": 4,
}
PRECIPITATION = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
LOW_VISIBILITY = {"Mist", "Fog", "Haze", "Smoke"}
SEVERE_WEATHER = {"Thunderstorm", "Snow", "Squall"}
RARE_WEATHER = {"Smoke", "Squall"}          # < 25 hours each: grouped as "Other" for one-hot
CONGESTION_THRESHOLD = 5500                  # Part 1 definition
CATEGORY_ORDER = ["Low", "Medium", "High", "Severe"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["date_time"]
    df["date"] = dt.dt.date
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.dayofyear
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek            # Monday = 0
    df["day_name"] = dt.dt.day_name()
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["day_type"] = np.select(
        [df["is_holiday"] == 1, df["is_weekend"] == 1], ["Holiday", "Weekend"], default="Weekday"
    )
    df["is_rush_hour"] = (
        (df["is_weekend"] == 0) & (df["is_holiday"] == 0) & df["hour"].isin([6, 7, 8, 15, 16, 17])
    ).astype(int)
    df["time_of_day"] = pd.cut(
        df["hour"], bins=[-1, 5, 9, 14, 18, 21, 23],
        labels=["Night", "AM Peak", "Midday", "PM Peak", "Evening", "Late Evening"],
    ).astype(str)
    logger.info("Time features added: hour, day_of_week, month, year, weekend/holiday/rush-hour flags, time_of_day")
    return df


def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """sin/cos encodings so that 23:00 sits next to 00:00 and Sunday next to Monday."""
    for col, period in (("hour", 24), ("day_of_week", 7), ("month", 12)):
        offset = 1 if col == "month" else 0
        angle = 2 * np.pi * (df[col] - offset) / period
        df[f"{col}_sin"] = np.sin(angle).round(6)
        df[f"{col}_cos"] = np.cos(angle).round(6)
        logger.debug("Cyclical %s: period=%d, sin range [%.3f, %.3f]", col, period,
                     df[f"{col}_sin"].min(), df[f"{col}_sin"].max())
    logger.info("Cyclical encodings added for hour (24), day_of_week (7) and month (12)")
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_c"] = (df["temp"] - 273.15).round(2)
    df["weather_severity"] = df["weather_main"].map(SEVERITY).fillna(1).astype(int)
    df["is_precipitation"] = (df["weather_main"].isin(PRECIPITATION) | (df["rain_1h"] > 0) | (df["snow_1h"] > 0)).astype(int)
    df["is_low_visibility"] = df["weather_main"].isin(LOW_VISIBILITY).astype(int)
    df["is_severe_weather"] = df["weather_main"].isin(SEVERE_WEATHER).astype(int)
    df["is_freezing"] = (df["temp_c"] <= 0).astype(int)
    df["temp_band"] = pd.cut(
        df["temp_c"], bins=[-60, -10, 0, 10, 20, 25, 50],
        labels=["< -10C", "-10-0C", "0-10C", "10-20C", "20-25C", "> 25C"],
    ).astype(str)

    group = df["weather_main"].where(~df["weather_main"].isin(RARE_WEATHER), "Other")
    dummies = pd.get_dummies(group, prefix="wx", dtype=int)
    df = pd.concat([df, dummies], axis=1)
    logger.debug("Weather one-hot columns: %s", list(dummies.columns))
    logger.info(
        "Weather features added: temp_c, severity score, precipitation/low-visibility/severe/freezing flags, "
        "%d one-hot weather columns", dummies.shape[1],
    )
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    mu, sigma = df["temp_c"].mean(), df["temp_c"].std()
    df["temp_c_z"] = ((df["temp_c"] - mu) / sigma).round(6)
    logger.debug("temp_c z-score parameters: mean=%.4f std=%.4f", mu, sigma)

    cmin, cmax = df["clouds_all"].min(), df["clouds_all"].max()
    span = cmax - cmin
    df["clouds_minmax"] = ((df["clouds_all"] - cmin) / span).round(6) if span > 0 else 0.0
    logger.debug("clouds_all min-max parameters: min=%s max=%s", cmin, cmax)

    for col in ("rain_1h", "snow_1h"):
        logged = np.log1p(df[col])
        lo, hi = logged.min(), logged.max()
        # a column with no variation (e.g. no snow in a short extract) scales to 0 rather than dividing by 0
        df[f"{col}_log_minmax"] = ((logged - lo) / (hi - lo)).round(6) if hi > lo else 0.0
        logger.debug("%s log1p min-max parameters: min=%.4f max=%.4f", col, lo, hi)
    logger.info("Scaled features added: temp_c_z (z-score), clouds_minmax, rain_1h_log_minmax, snow_1h_log_minmax")
    return df


def add_congestion_target(df: pd.DataFrame) -> pd.DataFrame:
    """Data-driven congestion category from the quartiles of traffic_volume.

    Low      volume <= Q1
    Medium   Q1 < volume <= Q2 (median)
    High     Q2 < volume <= Q3
    Severe   volume > Q3
    Quartiles split the hours into four equally sized groups, so the classes
    are balanced and the cut points follow the data instead of fixed numbers.
    """
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    logger.debug("Congestion quartile thresholds: Q1=%.1f, Q2=%.1f, Q3=%.1f", q1, q2, q3)

    def bucket(v: float) -> str:
        if v <= q1:
            return "Low"
        elif v <= q2:
            return "Medium"
        elif v <= q3:
            return "High"
        return "Severe"

    df["congestion_category"] = df["traffic_volume"].apply(bucket)
    df["congestion_level"] = df["congestion_category"].map({c: i for i, c in enumerate(CATEGORY_ORDER)})
    df["is_congested"] = (df["traffic_volume"] > CONGESTION_THRESHOLD).astype(int)
    counts = df["congestion_category"].value_counts().reindex(CATEGORY_ORDER).to_dict()
    logger.debug("Congestion category counts: %s", counts)
    logger.info("Target added: congestion_category (quartile-based) and is_congested (> %d vehicles)", CONGESTION_THRESHOLD)
    return df


def build_features(clean: pd.DataFrame) -> pd.DataFrame:
    logger.info("Feature engineering input shape: %d rows x %d columns", *clean.shape)
    df = clean.copy()
    df = add_time_features(df)
    df = add_cyclical_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_congestion_target(df)
    logger.info("Feature engineering output shape: %d rows x %d columns (%d features added)",
                df.shape[0], df.shape[1], df.shape[1] - clean.shape[1])
    return df
