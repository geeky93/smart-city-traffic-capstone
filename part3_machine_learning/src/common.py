"""Shared configuration for Part 3: paths, feature set, proxy label and data splits.

All Part 3 scripts start from the Part 2 pipeline output
(part2_python/output/traffic_features.csv), so cleaning and feature
engineering are done once and reused.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

logger = logging.getLogger(__name__)

PART3 = Path(__file__).resolve().parents[1]
REPO = PART3.parent
FEATURES_CSV = REPO / "part2_python" / "output" / "traffic_features.csv"
MODELS_DIR = PART3 / "models"
RESULTS_DIR = PART3 / "results"
FIG_DIR = RESULTS_DIR / "figures"
MLFLOW_DIR = PART3 / "mlflow"
MLFLOW_URI = f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(funcName)s | %(message)s"
RANDOM_STATE = 42

# Proxy accident-risk label: see "Note Before You Start" in the capstone brief
SEVERE_WEATHER = ["Thunderstorm", "Snow", "Squall"]

# Chronological split: train on Oct 2012 to Dec 2017, test on Jan to Sep 2018 (unseen future)
TEST_START = pd.Timestamp("2018-01-01")
VALID_START = pd.Timestamp("2017-10-01")   # used only for LSTM early stopping

WEATHER_ONEHOT = ["wx_Clear", "wx_Clouds", "wx_Drizzle", "wx_Fog", "wx_Haze", "wx_Mist",
                  "wx_Other", "wx_Rain", "wx_Snow", "wx_Thunderstorm"]

# Common feature set shared by every supervised model (Task 1)
TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday", "is_rush_hour"]
CYCLICAL_FEATURES = ["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos"]
WEATHER_FEATURES = WEATHER_ONEHOT + ["weather_severity", "is_precipitation", "is_low_visibility",
                                     "is_severe_weather", "temp_c", "rain_1h", "snow_1h", "clouds_all"]
FEATURES = TIME_FEATURES + CYCLICAL_FEATURES + WEATHER_FEATURES

REG_TARGET = "traffic_volume"
CLF_TARGET = "high_risk"


def setup_logging(log_file: Path, level: int = logging.INFO, console_level: int | None = None) -> None:
    """Configure console + file handlers. Call only from a script's main().

    console_level lets end-user tools (recommender CLI) show only warnings on screen
    while the full INFO trail still goes to the log file.
    """
    fmt = logging.Formatter(LOG_FORMAT)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    console = logging.StreamHandler(sys.stderr if console_level else sys.stdout)
    console.setLevel(console_level or level)
    file_handler = logging.FileHandler(log_file, mode="a" if console_level else "w", encoding="utf-8")
    file_handler.setLevel(level)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    for h in (console, file_handler):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("matplotlib", "PIL", "mlflow", "alembic", "urllib3", "git", "numba", "shap", "httpx",
                  "lightgbm", "fontTools", "graphviz"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def use_experiment(name: str) -> None:
    """Point MLflow at the project store and select an experiment whose artifacts stay in mlflow/artifacts/.

    Without an explicit artifact location MLflow would write to ./mlruns in whatever folder the
    script is started from.
    """
    import mlflow

    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(MLFLOW_DIR / "artifacts" / name).resolve().as_uri())
    mlflow.set_experiment(name)


def add_proxy_label(df: pd.DataFrame) -> pd.DataFrame:
    """Proxy accident-risk label exactly as specified in the brief.

    congestion_category comes from Part 2 (quartiles of traffic_volume):
    Low <= Q1 < Medium <= Q2 < High <= Q3 < Severe.
    high_risk = High/Severe congestion AND (severe weather OR low visibility).
    This label is a teaching proxy. It does NOT predict real accidents.
    """
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy label high_risk created: %d positives (%.1f%% of %d hours)",
                int(df["high_risk"].sum()), 100 * df["high_risk"].mean(), len(df))
    return df


def load_features(exclude_anomalies: bool = True) -> pd.DataFrame:
    try:
        df = pd.read_csv(FEATURES_CSV, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError:
        logger.error("Features file missing: %s. Run part2_python/pipeline.py first.", FEATURES_CSV)
        raise
    logger.info("Loaded Part 2 features: %d rows x %d columns", *df.shape)
    for col in WEATHER_ONEHOT:          # keep the column set stable even if a class is absent
        if col not in df:
            df[col] = 0
    if exclude_anomalies:
        n = int(df["is_volume_anomaly"].sum())
        df = df[df["is_volume_anomaly"] == 0].copy()
        logger.warning("Excluded %d hour(s) flagged as sensor anomalies in Part 2 from modelling", n)
    df = add_proxy_label(df)
    return df.sort_values("date_time").reset_index(drop=True)


def time_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["date_time"] < TEST_START]
    test = df[df["date_time"] >= TEST_START]
    logger.info("Chronological split: train %d rows (%s to %s), test %d rows (%s to %s)",
                len(train), train.date_time.min().date(), train.date_time.max().date(),
                len(test), test.date_time.min().date(), test.date_time.max().date())
    return train, test


def congestion_thresholds(df: pd.DataFrame) -> dict:
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).values
    return {"q1": float(q1), "q2": float(q2), "q3": float(q3)}


def categorise(volume: float, th: dict) -> str:
    if volume <= th["q1"]:
        return "Low"
    if volume <= th["q2"]:
        return "Medium"
    if volume <= th["q3"]:
        return "High"
    return "Severe"


def features_from_inputs(timestamps: pd.DatetimeIndex, weather_main: str, temp_c: float, rain_1h: float = 0.0,
                         snow_1h: float = 0.0, clouds_all: int = 50, is_holiday: int = 0) -> pd.DataFrame:
    """Build model-ready rows for arbitrary (future) hours, as used by the API and recommender."""
    severity = {"Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Drizzle": 2, "Fog": 3,
                "Rain": 3, "Snow": 4, "Thunderstorm": 4, "Squall": 4}
    if weather_main not in severity:
        raise ValueError(f"Unknown weather_main '{weather_main}'. Valid: {sorted(severity)}")
    ts = pd.DatetimeIndex(timestamps)
    df = pd.DataFrame({"date_time": ts})
    df["hour"] = ts.hour
    df["day_of_week"] = ts.dayofweek
    df["month"] = ts.month
    df["is_weekend"] = (ts.dayofweek >= 5).astype(int)
    df["is_holiday"] = int(is_holiday)
    df["is_rush_hour"] = ((df.is_weekend == 0) & (df.is_holiday == 0) & df.hour.isin([6, 7, 8, 15, 16, 17])).astype(int)
    for col, period, off in (("hour", 24, 0), ("day_of_week", 7, 0), ("month", 12, 1)):
        ang = 2 * np.pi * (df[col] - off) / period
        df[f"{col}_sin"], df[f"{col}_cos"] = np.sin(ang), np.cos(ang)
    group = "Other" if weather_main in ("Smoke", "Squall") else weather_main
    for c in WEATHER_ONEHOT:
        df[c] = int(c == f"wx_{group}")
    df["weather_severity"] = severity[weather_main]
    df["is_precipitation"] = int(weather_main in {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"} or rain_1h > 0 or snow_1h > 0)
    df["is_low_visibility"] = int(weather_main in {"Mist", "Fog", "Haze", "Smoke"})
    df["is_severe_weather"] = int(weather_main in SEVERE_WEATHER)
    df["temp_c"], df["rain_1h"], df["snow_1h"], df["clouds_all"] = temp_c, rain_1h, snow_1h, clouds_all
    return df
