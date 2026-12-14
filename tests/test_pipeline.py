"""Unit tests for the Part 2 pipeline and feature engineering.

Run from the repository root:  python -m pytest -q
The tests use small synthetic tables, so they run in a few seconds and do not touch project outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "part2_python"))

import feature_engineering as fe  # noqa: E402
import pipeline as pl  # noqa: E402


def raw_frame(rows: int = 48) -> pd.DataFrame:
    """A small raw table in the source format: hourly rows over two days."""
    times = pd.date_range("2017-07-03 00:00", periods=rows, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "holiday": ["None"] * rows,
        "temp": rng.uniform(280, 300, rows).round(2),
        "rain_1h": np.zeros(rows),
        "snow_1h": np.zeros(rows),
        "clouds_all": rng.integers(0, 100, rows),
        "weather_main": rng.choice(["Clear", "Clouds", "Rain"], rows),
        "weather_description": ["sky is clear"] * rows,
        "date_time": times.strftime("%Y-%m-%d %H:%M:%S"),
        "traffic_volume": rng.integers(200, 7000, rows),
    })


# ---------------------------------------------------------------- loading and schema
def test_missing_file_raises_data_load_error(tmp_path):
    with pytest.raises(pl.DataLoadError):
        pl.load_raw_data(tmp_path / "does_not_exist.csv")


def test_empty_file_raises_data_load_error(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(pl.DataLoadError):
        pl.load_raw_data(empty)


def test_schema_rejects_missing_column():
    with pytest.raises(pl.SchemaValidationError, match="traffic_volume"):
        pl.validate_schema(raw_frame().drop(columns="traffic_volume"))


def test_schema_rejects_non_numeric_column():
    df = raw_frame().astype({"temp": str})
    with pytest.raises(pl.SchemaValidationError, match="temp"):
        pl.validate_schema(df)


def test_schema_accepts_valid_frame():
    pl.validate_schema(raw_frame())  # no exception


# ---------------------------------------------------------------- cleaning steps
def test_exact_duplicates_are_removed():
    df = raw_frame()
    df = pd.concat([df, df.head(3)], ignore_index=True)
    df = pl.parse_datetimes(df)
    assert len(pl.remove_exact_duplicates(df)) == 48


def test_repeated_hour_keeps_most_severe_weather():
    df = raw_frame(2)
    extra = df.iloc[[0]].assign(weather_main="Snow")
    df = pl.parse_datetimes(pd.concat([df, extra], ignore_index=True))
    out = pl.collapse_repeated_hours(df)
    assert len(out) == 2
    assert out.loc[0, "weather_main"] == "Snow"


def test_impossible_temperature_is_imputed_with_monthly_median():
    df = pl.parse_datetimes(raw_frame())
    df.loc[5, "temp"] = 0.0
    expected = df.loc[df.index != 5, "temp"].median()
    out = pl.handle_impossible_values(df.copy())
    assert out.loc[5, "temp"] == pytest.approx(expected)


def test_missing_values_are_handled():
    df = pl.parse_datetimes(raw_frame())
    df.loc[3, "temp"] = np.nan
    df.loc[4, "weather_main"] = np.nan
    df.loc[6, "traffic_volume"] = np.nan
    out = pl.handle_missing_values(df)
    assert len(out) == 47                          # row without the target is dropped
    assert out[["temp", "weather_main"]].isna().sum().sum() == 0


def test_holiday_label_applies_to_whole_day():
    df = raw_frame()
    df.loc[0, "holiday"] = "Independence Day"     # only midnight is labelled in the source
    df = pl.propagate_holidays(pl.parse_datetimes(df))
    first_day = df["date_time"].dt.date == df["date_time"].dt.date.iloc[0]
    assert df.loc[first_day, "is_holiday"].all() and not df.loc[~first_day, "is_holiday"].any()


def test_target_is_never_modified_by_cleaning():
    raw = raw_frame()
    clean = pl.clean_data(raw.copy())
    assert clean["traffic_volume"].tolist() == raw["traffic_volume"].tolist()


# ---------------------------------------------------------------- feature engineering
def test_features_have_expected_columns_and_ranges():
    clean = pl.clean_data(raw_frame())
    feats = fe.build_features(clean)
    for col in ["hour_sin", "hour_cos", "day_of_week_sin", "month_cos", "temp_c", "temp_c_z",
                "clouds_minmax", "weather_severity", "congestion_category", "is_congested"]:
        assert col in feats
    assert feats["hour_sin"].between(-1, 1).all() and feats["clouds_minmax"].between(0, 1).all()
    assert abs(feats["temp_c_z"].mean()) < 1e-6
    assert (feats["temp_c"] - (feats["temp"] - 273.15)).abs().max() < 0.01


def test_quartile_congestion_classes_are_balanced():
    clean = pl.clean_data(raw_frame(400))
    counts = fe.build_features(clean)["congestion_category"].value_counts()
    assert set(counts.index) == {"Low", "Medium", "High", "Severe"}
    assert counts.max() - counts.min() <= 2
