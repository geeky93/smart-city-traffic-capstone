"""Smart City Traffic Intelligence: reproducible data pipeline (Part 2, Task 1).

This is the entry point of Part 2. It is the only module that configures
logging handlers. Every other module only calls logging.getLogger(__name__).

Stages
    1. load      read the raw CSV with explicit error handling
    2. validate  check the schema before anything else touches the data
    3. clean     standardise text, parse dates, remove duplicates, fix
                 impossible values (each step logged separately)
    4. features  feature_engineering.build_features()
    5. figures   visualizations.make_all_figures()

Usage
    python pipeline.py                     # normal run (INFO and above)
    python pipeline.py --debug             # also show DEBUG intermediate values
    python pipeline.py --input path/to.csv --log-file logs/run.log
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import feature_engineering
import visualizations

# Logger for this module. Handlers are attached in setup_logging(), and only
# when this file is run as the entry point.
logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_INPUT = REPO_ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
OUTPUT_DIR = HERE / "output"
FIGURE_DIR = HERE / "figures"
DEFAULT_LOG = HERE / "pipeline.log"

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(funcName)s | %(message)s"

EXPECTED_COLUMNS = {
    "holiday": "object",
    "temp": "number",
    "rain_1h": "number",
    "snow_1h": "number",
    "clouds_all": "number",
    "weather_main": "object",
    "weather_description": "object",
    "date_time": "object",
    "traffic_volume": "number",
}

# Physically plausible limits used to detect impossible sensor readings
TEMP_MIN_K, TEMP_MAX_K = 220.0, 320.0   # about -53 C to 47 C (Minnesota record low is -51 C)
RAIN_MAX_MM_PER_HOUR = 300.0            # world record hourly rainfall is about 305 mm
SNOW_MAX_MM_PER_HOUR = 100.0
CLOUDS_RANGE = (0, 100)

# Severity ranking used when one hour has several weather rows (keep the worst)
WEATHER_SEVERITY = {
    "Clear": 0, "Clouds": 1, "Haze": 2, "Mist": 2, "Smoke": 2, "Drizzle": 2,
    "Fog": 3, "Rain": 3, "Snow": 4, "Thunderstorm": 4, "Squall": 4,
}


class PipelineError(Exception):
    """Base class for errors that should stop the pipeline cleanly."""


class DataLoadError(PipelineError):
    """The raw file could not be read or parsed."""


class SchemaValidationError(PipelineError):
    """The raw data does not have the expected columns or types."""


# ---------------------------------------------------------------------------
# Logging configuration (entry point only)
# ---------------------------------------------------------------------------
def setup_logging(log_file: Path, debug: bool = False) -> None:
    """Send log records to the console and to a log file with one shared format."""
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.setLevel(level)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(console)
    root.addHandler(file_handler)
    # Keep third-party libraries quiet even in DEBUG mode
    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Stage 1: load
# ---------------------------------------------------------------------------
def load_raw_data(path: Path) -> pd.DataFrame:
    """Read the raw CSV. Missing holidays are the literal text 'None' in the file."""
    try:
        with path.open("r", encoding="utf-8") as fh:
            df = pd.read_csv(fh, keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise DataLoadError(f"Raw data file not found: {path}") from exc
    except PermissionError as exc:
        raise DataLoadError(f"No permission to read: {path}") from exc
    except UnicodeDecodeError as exc:
        raise DataLoadError(f"File is not valid UTF-8 text: {path}") from exc
    except pd.errors.EmptyDataError as exc:
        raise DataLoadError(f"File is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise DataLoadError(f"CSV could not be parsed: {path}") from exc

    logger.info("Loaded raw file %s: %d rows x %d columns", path.name, df.shape[0], df.shape[1])
    return df


# ---------------------------------------------------------------------------
# Stage 2: validate schema (runs before any processing)
# ---------------------------------------------------------------------------
def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaValidationError(f"Missing expected columns: {missing}")

    unexpected = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if unexpected:
        logger.warning("Ignoring %d unexpected column(s): %s", len(unexpected), unexpected)

    for col, kind in EXPECTED_COLUMNS.items():
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        if kind == "number" and not is_numeric:
            raise SchemaValidationError(f"Column '{col}' should be numeric but is {df[col].dtype}")
        logger.debug("Column %-20s dtype=%s nulls=%d", col, df[col].dtype, df[col].isna().sum())

    if df.empty:
        raise SchemaValidationError("Dataset has no rows")
    logger.info("Schema validated: all %d expected columns present with valid types", len(EXPECTED_COLUMNS))


# ---------------------------------------------------------------------------
# Stage 3: cleaning (each step logs its own message)
# ---------------------------------------------------------------------------
def strip_whitespace(df: pd.DataFrame) -> pd.DataFrame:
    text_cols = ["holiday", "weather_main", "weather_description", "date_time"]
    changed = 0
    for col in text_cols:
        stripped = df[col].astype("string").str.strip()
        changed += int((stripped != df[col].astype("string")).sum())
        df[col] = stripped
    if changed:
        logger.warning("Whitespace: modified %d cell(s) with leading/trailing spaces", changed)
    else:
        logger.info("Whitespace: no leading/trailing spaces found in text columns")
    return df


def standardise_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Unify spelling/case of weather labels and holiday placeholders."""
    before_main = df["weather_main"].copy()
    df["weather_main"] = df["weather_main"].str.title()
    n_main = int((before_main != df["weather_main"]).sum())

    before_desc = df["weather_description"].copy()
    df["weather_description"] = df["weather_description"].str.lower()
    n_desc = int((before_desc != df["weather_description"]).sum())

    if n_main:
        logger.warning("Categoricals: standardised case of %d weather_main value(s)", n_main)
    if n_desc:
        examples = sorted(set(before_desc[before_desc != df["weather_description"]]))
        logger.warning(
            "Categoricals: lower-cased %d weather_description value(s) to merge duplicate labels %s",
            n_desc, examples,
        )

    unknown = sorted(set(df["weather_main"]) - set(WEATHER_SEVERITY))
    if unknown:
        logger.warning("Categoricals: %d weather_main label(s) not in severity map: %s", len(unknown), unknown)

    missing_holiday = df["holiday"].isna() | df["holiday"].isin(["", "none", "NONE", "None"])
    df.loc[missing_holiday, "holiday"] = "None"
    logger.info(
        "Categoricals: holiday standardised: %d labelled holiday rows, %d rows set to 'None'",
        int((~missing_holiday).sum()), int(missing_holiday.sum()),
    )
    return df


def parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    parsed = pd.to_datetime(df["date_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    bad = int(parsed.isna().sum())
    if bad:
        logger.warning("Datetime: dropped %d row(s) whose date_time could not be parsed", bad)
    else:
        logger.info("Datetime: all %d date_time values parsed (format YYYY-MM-DD HH:MM:SS)", len(df))
    df = df.assign(date_time=parsed).dropna(subset=["date_time"])

    out_of_range = ~df["date_time"].between("2012-01-01", "2018-12-31 23:59:59")
    if out_of_range.any():
        logger.warning("Datetime: dropped %d row(s) outside the 2012-2018 study period", int(out_of_range.sum()))
        df = df[~out_of_range]
    return df.sort_values("date_time").reset_index(drop=True)


def propagate_holidays(df: pd.DataFrame) -> pd.DataFrame:
    """The source only labels 00:00 of a holiday. Apply the label to the whole day."""
    labelled = df.loc[df["holiday"] != "None", ["date_time", "holiday"]]
    dates = df["date_time"].dt.normalize()
    modified = 0
    for _, row in labelled.iterrows():  # one iteration per holiday date
        same_day = (dates == row["date_time"].normalize()) & (df["holiday"] == "None")
        modified += int(same_day.sum())
        df.loc[same_day, "holiday"] = row["holiday"]
    df["is_holiday"] = (df["holiday"] != "None").astype(int)
    logger.warning(
        "Holidays: labelled %d additional hourly row(s) across %d holiday dates "
        "(reason: source flags only the midnight record)", modified, labelled["date_time"].dt.date.nunique(),
    )
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Treat genuinely missing (null) values, column by column.

    traffic_volume        the target is never invented: rows without it are dropped
    temp, rain, snow,     numeric weather readings: median of the same year-month
    clouds_all
    weather_main /        categorical weather: most frequent label in the same year-month,
    weather_description   falling back to the overall mode
    (holiday nulls are handled in standardise_categoricals as 'None')
    """
    null_counts = df.isna().sum()
    logger.debug("Null counts before treatment: %s", null_counts[null_counts > 0].to_dict() or "none")
    if null_counts.sum() == 0:
        logger.info("Missing values: none found in any column (holiday placeholders already standardised)")
        return df

    if null_counts["traffic_volume"]:
        logger.warning("Missing values: dropped %d row(s) without traffic_volume (reason: target is never imputed)",
                       int(null_counts["traffic_volume"]))
        df = df.dropna(subset=["traffic_volume"]).reset_index(drop=True)

    for col in ("temp", "rain_1h", "snow_1h", "clouds_all"):
        mask = df[col].isna()
        if mask.any():
            df = impute_by_month(df, col, mask, "value missing in the source file")

    period = df["date_time"].dt.to_period("M")
    for col in ("weather_main", "weather_description"):
        mask = df[col].isna()
        if not mask.any():
            continue
        overall = df[col].mode().iloc[0]
        monthly_mode = df[~mask].groupby(period[~mask])[col].agg(lambda s: s.mode().iloc[0])
        df.loc[mask, col] = period[mask].map(monthly_mode).fillna(overall)
        logger.warning("Missing values: filled %d %s value(s) with the most frequent label of the same month",
                       int(mask.sum()), col)
    return df


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    dup = df.duplicated()
    n = int(dup.sum())
    if n:
        logger.warning("Duplicates: dropped %d exact duplicate row(s) (reason: identical in every column)", n)
    else:
        logger.info("Duplicates: no exact duplicate rows found")
    return df[~dup].reset_index(drop=True)


def collapse_repeated_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per timestamp (the most severe weather) so each hour counts once."""
    n_before = len(df)
    repeated_hours = int(df["date_time"].duplicated(keep=False).groupby(df["date_time"]).any().sum())
    conflicting = df.groupby("date_time")["traffic_volume"].nunique()
    if (conflicting > 1).any():
        logger.warning("Repeated hours: %d timestamp(s) carry different volumes; keeping the first", int((conflicting > 1).sum()))

    df = df.assign(_sev=df["weather_main"].map(WEATHER_SEVERITY).fillna(0))
    df = (
        df.sort_values(["date_time", "_sev"], ascending=[True, False])
        .drop_duplicates("date_time", keep="first")
        .drop(columns="_sev")
        .reset_index(drop=True)
    )
    logger.warning(
        "Repeated hours: dropped %d row(s) across %d timestamps that were logged with more than one weather "
        "condition (reason: same hour and volume counted twice; kept the most severe weather)",
        n_before - len(df), repeated_hours,
    )
    return df


def impute_by_month(df: pd.DataFrame, col: str, bad_mask: pd.Series, reason: str) -> pd.DataFrame:
    """Replace flagged values with the median of valid values in the same year-month."""
    n_bad = int(bad_mask.sum())
    if n_bad == 0:
        logger.info("%s: no impossible values found", col)
        return df

    period = df["date_time"].dt.to_period("M")
    global_median = float(df.loc[~bad_mask, col].median())
    for month in sorted(period[bad_mask].unique()):  # loop over each affected month
        in_month = period == month
        valid = df.loc[in_month & ~bad_mask, col]
        fill = float(valid.median()) if len(valid) else global_median
        targets = in_month & bad_mask
        logger.debug("%s: month %s median=%.3f applied to %d row(s)", col, month, fill, int(targets.sum()))
        df.loc[targets, col] = fill
    logger.warning("%s: imputed %d row(s) with the monthly median (reason: %s)", col, n_bad, reason)
    return df


def handle_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    temp_bad = ~df["temp"].between(TEMP_MIN_K, TEMP_MAX_K)
    df = impute_by_month(df, "temp", temp_bad,
                         f"temperature outside {TEMP_MIN_K:.0f}-{TEMP_MAX_K:.0f} K, e.g. 0 K sensor faults")

    rain_bad = (df["rain_1h"] < 0) | (df["rain_1h"] > RAIN_MAX_MM_PER_HOUR)
    if rain_bad.any():
        logger.debug("rain_1h impossible values: %s", df.loc[rain_bad, "rain_1h"].tolist())
    df = impute_by_month(df, "rain_1h", rain_bad,
                         f"rainfall above {RAIN_MAX_MM_PER_HOUR:.0f} mm/h is physically implausible")

    snow_bad = (df["snow_1h"] < 0) | (df["snow_1h"] > SNOW_MAX_MM_PER_HOUR)
    df = impute_by_month(df, "snow_1h", snow_bad, "snowfall outside 0-100 mm/h")

    clouds_bad = ~df["clouds_all"].between(*CLOUDS_RANGE)
    if clouds_bad.any():
        df.loc[clouds_bad, "clouds_all"] = df["clouds_all"].clip(*CLOUDS_RANGE)
        logger.warning("clouds_all: clipped %d row(s) to 0-100 percent (reason: cloud cover is a percentage)", int(clouds_bad.sum()))
    else:
        logger.info("clouds_all: all values inside 0-100 percent")

    neg = df["traffic_volume"] < 0
    if neg.any():
        logger.warning("traffic_volume: dropped %d row(s) with negative counts", int(neg.sum()))
        df = df[~neg]
    else:
        logger.info("traffic_volume: no negative counts")
    return df


def flag_volume_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Flag (do not delete) daytime near-zero counts: likely sensor outages or road closures.

    Traffic_volume is the modelling target, so it is never imputed. The
    flag lets Part 3 exclude these hours from model training.
    """
    q1, q3 = df["traffic_volume"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    logger.debug("traffic_volume IQR fences: low=%.1f high=%.1f (Q1=%.1f, Q3=%.1f)", lo, hi, q1, q3)
    n_iqr = int((~df["traffic_volume"].between(lo, hi)).sum())
    logger.info("traffic_volume: %d value(s) outside the IQR fences (bounded counts, none removed)", n_iqr)

    hour = df["date_time"].dt.hour
    anomalous = (df["traffic_volume"] < 100) & hour.between(6, 20) & (df["is_holiday"] == 0)
    df["is_volume_anomaly"] = anomalous.astype(int)
    if anomalous.any():
        logger.warning(
            "traffic_volume: flagged %d daytime hour(s) with < 100 vehicles as anomalies "
            "(reason: likely sensor outage/closure; kept in data, excluded from model training)",
            int(anomalous.sum()),
        )
    return df


def report_coverage(df: pd.DataFrame) -> None:
    """Log how many hours are missing from the hourly series (gaps are reported, not imputed)."""
    full_range = pd.date_range(df["date_time"].min(), df["date_time"].max(), freq="h")
    gaps = full_range.difference(df["date_time"])
    if len(gaps) == 0:
        logger.info("Coverage: complete hourly series, %d hours with no gaps", len(full_range))
        return
    gap_series = pd.Series(gaps)
    runs = (gap_series.diff() != pd.Timedelta(hours=1)).cumsum()
    longest = gap_series.groupby(runs).agg(["size", "min", "max"]).sort_values("size").iloc[-1]
    logger.warning(
        "Coverage: %d of %d hours (%.1f%%) are missing from the series; longest gap %d hours "
        "(~%.0f days, %s to %s). Gaps are not imputed",
        len(gaps), len(full_range), 100 * len(gaps) / len(full_range), longest["size"], longest["size"] / 24,
        longest["min"].strftime("%Y-%m-%d"), longest["max"].strftime("%Y-%m-%d"),
    )


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Cleaning started on %d rows", len(df))
    df = strip_whitespace(df)
    df = standardise_categoricals(df)
    df = parse_datetimes(df)
    df = handle_missing_values(df)
    df = remove_exact_duplicates(df)
    df = propagate_holidays(df)
    df = collapse_repeated_hours(df)
    df = handle_impossible_values(df)
    df = flag_volume_anomalies(df)
    report_coverage(df)
    logger.info("Cleaning finished: %d rows x %d columns remain", *df.shape)
    return df


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s (%d rows x %d columns)", path.relative_to(HERE), *df.shape)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run_pipeline(input_path: Path) -> pd.DataFrame:
    raw = load_raw_data(input_path)
    validate_schema(raw)
    clean = clean_data(raw)
    save_csv(clean, OUTPUT_DIR / "traffic_clean.csv")

    features = feature_engineering.build_features(clean)
    save_csv(features, OUTPUT_DIR / "traffic_features.csv")

    saved = visualizations.make_all_figures(features, FIGURE_DIR)
    logger.info("Pipeline completed successfully: %d figures produced", len(saved))
    return features


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Traffic analytics data pipeline")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="raw CSV path")
    p.add_argument("--log-file", type=Path, default=DEFAULT_LOG, help="log file path (default: pipeline.log)")
    p.add_argument("--debug", action="store_true", help="log DEBUG-level intermediate values")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_file, debug=args.debug)
    try:
        shown = args.input.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        shown = str(args.input)
    logger.info("Pipeline started (input=%s, debug=%s)", shown, args.debug)
    try:
        run_pipeline(args.input)
    except PipelineError:
        logger.error("Pipeline stopped: input data problem", exc_info=True)
        return 1
    except (OSError, KeyError, ValueError, TypeError):
        logger.error("Pipeline stopped: unexpected processing error", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
