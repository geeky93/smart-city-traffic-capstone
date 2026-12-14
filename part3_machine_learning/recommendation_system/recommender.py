"""Part 3, Task 5: travel-time recommendation system for the I-94 westbound corridor.

The dataset covers one corridor, so the system recommends WHEN to travel, not which route.

How it works
    1. Build the candidate hours inside the user's travel window for the chosen date, or for a
       representative day of the chosen day type.
    2. Score every hour with two signals:
         model      the champion LightGBM regressor (Task 1) predicts volume for that hour,
                    day type and the weather supplied (forecast weather)
         history    the median volume for the same day type, hour and weather group in
                    2012-2018, together with the share of those hours that were congested
       Blended score = 0.6 x model + 0.4 x history. The model reacts to the date, temperature and
       weather; history anchors it to what actually happened.
    3. Rank departure windows of the requested duration and return the best and worst windows,
       expected congestion category and a plain-language recommendation.

CLI examples
    python recommendation_system/recommender.py --day-type weekday --earliest 6 --latest 20
    python recommendation_system/recommender.py --date 2018-10-15 --weather Rain --temp 8 --earliest 7 --latest 19 --duration 2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import common as C  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_WEIGHT = 0.6
REPRESENTATIVE_DATES = {"weekday": "2018-10-17", "weekend": "2018-10-20", "holiday": "2018-09-03"}  # Wed / Sat / Labor Day
TYPICAL_TEMP = {1: -10, 2: -8, 3: 0, 4: 8, 5: 15, 6: 21, 7: 23, 8: 22, 9: 17, 10: 9, 11: 1, 12: -7}


def weather_group(w: str) -> str:
    if w in ("Rain", "Drizzle"):
        return "Rain"
    if w in ("Snow", "Thunderstorm", "Squall"):
        return "Severe"
    if w in ("Mist", "Fog", "Haze", "Smoke"):
        return "LowVisibility"
    return w  # Clear / Clouds


@dataclass
class Recommendation:
    day_type: str
    date: str | None
    weather: str
    window: str
    best_window: str
    best_expected_volume: int
    best_category: str
    worst_window: str
    worst_expected_volume: int
    worst_category: str
    reduction_pct: float
    hourly: list
    message: str


class TravelTimeRecommender:
    def __init__(self, model_path: Path | None = None, history_end: pd.Timestamp | None = None):
        """history_end limits the historical profiles to data before that time (used for honest backtests)."""
        self.model = joblib.load(model_path or C.MODELS_DIR / "regressor_champion.joblib")
        df = C.load_features()
        self.thresholds = C.congestion_thresholds(df)
        if history_end is not None:
            df = df[df["date_time"] < history_end]
        df = df.assign(wgroup=df["weather_main"].map(weather_group), dtype=df["day_type"].str.lower())
        self.history = df.groupby(["dtype", "wgroup", "hour"]).agg(
            hist_median=("traffic_volume", "median"), hist_congested=("is_congested", "mean"), n=("traffic_volume", "size"))
        self.history_any = df.groupby(["dtype", "hour"]).agg(
            hist_median=("traffic_volume", "median"), hist_congested=("is_congested", "mean"), n=("traffic_volume", "size"))
        logger.info("Recommender ready: champion model loaded, %d historical profile cells", len(self.history))

    def _history_lookup(self, day_type: str, wgroup: str, hour: int) -> tuple[float, float]:
        key = (day_type, wgroup, hour)
        if key in self.history.index and self.history.loc[key, "n"] >= 15:
            row = self.history.loc[key]
        else:  # too little history for this weather: fall back to all weather
            row = self.history_any.loc[(day_type, hour)]
        return float(row["hist_median"]), float(row["hist_congested"])

    def recommend(self, day_type: str = "weekday", date: str | None = None, weather: str = "Clear",
                  temp_c: float | None = None, earliest: int = 6, latest: int = 20, duration: int = 1) -> Recommendation:
        if not (0 <= earliest <= latest <= 23):
            raise ValueError("Require 0 <= earliest <= latest <= 23")
        if not 1 <= duration <= latest - earliest + 1:
            raise ValueError(f"duration must be between 1 and {latest - earliest + 1} hours")
        is_holiday = 0
        if date:
            day = pd.Timestamp(date)
            day_type = "weekend" if day.dayofweek >= 5 else "weekday"
            if day_type == "weekday" and day_type_override_holiday(day):
                day_type, is_holiday = "holiday", 1
        else:
            if day_type not in REPRESENTATIVE_DATES:
                raise ValueError("day_type must be weekday, weekend or holiday")
            day = pd.Timestamp(REPRESENTATIVE_DATES[day_type])
            is_holiday = int(day_type == "holiday")
        temp = TYPICAL_TEMP[day.month] if temp_c is None else float(temp_c)
        hours = pd.date_range(day + pd.Timedelta(hours=earliest), day + pd.Timedelta(hours=latest), freq="h")
        X = C.features_from_inputs(hours, weather_main=weather, temp_c=temp, is_holiday=is_holiday,
                                   rain_1h=0.5 if weather in ("Rain", "Drizzle", "Thunderstorm") else 0.0,
                                   snow_1h=0.2 if weather == "Snow" else 0.0,
                                   clouds_all=0 if weather == "Clear" else 75)
        model_pred = self.model.predict(X[C.FEATURES])
        hist = [self._history_lookup(day_type, weather_group(weather), h) for h in hours.hour]
        scores = pd.DataFrame({"hour": hours.hour, "model": model_pred, "history": [h[0] for h in hist],
                               "pct_congested": [h[1] for h in hist]})
        scores["expected"] = MODEL_WEIGHT * scores["model"] + (1 - MODEL_WEIGHT) * scores["history"]
        roll = scores["expected"].rolling(duration).mean()
        best_end, worst_end = int(roll.idxmin()), int(roll.idxmax())
        b0, w0 = scores.loc[best_end - duration + 1, "hour"], scores.loc[worst_end - duration + 1, "hour"]
        b_vol, w_vol = float(roll[best_end]), float(roll[worst_end])
        fmt = lambda h0: f"{h0:02d}:00-{h0 + duration - 1:02d}:59"  # noqa: E731
        span = lambda h0: f"{h0:02d}:00 and {(h0 + duration) % 24:02d}:00"  # noqa: E731
        reduction = 100 * (1 - b_vol / w_vol)
        cat_b, cat_w = C.categorise(b_vol, self.thresholds), C.categorise(w_vol, self.thresholds)
        when = f"on {day:%A %d %B %Y}" if date else f"for a typical {day_type} journey"
        wx = "" if weather == "Clear" else f" in {weather.lower()} conditions"
        msg = (f"{when[0].upper() + when[1:]}{wx}, consider travelling between {span(b0)}, when traffic is expected "
               f"to be around {b_vol:,.0f} vehicles per hour ({cat_b.lower()} congestion). Avoid travelling between {span(w0)}, when volumes "
               f"typically reach {w_vol:,.0f} vehicles per hour ({cat_w.lower()}); travelling in the recommended window "
               f"means about {reduction:.0f}% less traffic.")
        if day_type == "weekday" and weather in ("Snow", "Thunderstorm", "Fog") and b0 in (6, 7, 8, 15, 16, 17):
            msg += " Weather may slow travel even at lower volumes: allow extra time."
        rec = Recommendation(day_type, str(day.date()) if date else None, weather, f"{earliest:02d}:00-{latest:02d}:59",
                             fmt(b0), round(b_vol), cat_b, fmt(w0), round(w_vol), cat_w, round(reduction, 1),
                             scores.round(1).to_dict(orient="records"), msg)
        logger.info("Recommendation for %s/%s window %s: best %s (%.0f), worst %s (%.0f)", day_type, weather,
                    rec.window, rec.best_window, b_vol, rec.worst_window, w_vol)
        return rec


def day_type_override_holiday(day: pd.Timestamp) -> bool:
    """US federal holidays present in the data (fixed-date and common Monday holidays)."""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start=day - pd.Timedelta(days=1), end=day + pd.Timedelta(days=1))
    return day.normalize() in hol


def backtest_recommendations() -> pd.DataFrame:
    """Check the recommendations against what actually happened on every day of the 2018 hold-out.

    The recommender is rebuilt with history up to Dec 2017 only (the champion model is also trained only
    to Dec 2017), so nothing from 2018 leaks into the advice. For each complete 2018 day and travel window,
    the day's own date, most common weather and mean temperature are passed in (as a forecast would be),
    and the advised hour is compared with the ACTUAL hourly volumes of that day.
    """
    rec = TravelTimeRecommender(history_end=C.TEST_START)
    actual = C.load_features()
    actual = actual[actual["date_time"] >= C.TEST_START]
    windows = [("weekday", 6, 21), ("weekday", 9, 15), ("weekend", 8, 20)]
    rows = []
    for day, g in actual.groupby(actual["date_time"].dt.normalize()):
        day_type = "weekend" if day.dayofweek >= 5 else "weekday"
        for wtype, start, end in windows:
            if wtype != day_type:
                continue
            hours = g[g["hour"].between(start, end)].set_index("hour")["traffic_volume"]
            if len(hours) != end - start + 1:          # skip days with missing hours in the window
                continue
            in_window = g[g["hour"].between(start, end)]
            r = rec.recommend(date=str(day.date()), weather=in_window["weather_main"].mode().iloc[0],
                              temp_c=float(in_window["temp_c"].mean()), earliest=start, latest=end)
            best_h, worst_h = int(r.best_window[:2]), int(r.worst_window[:2])
            rank = int((hours < hours[best_h]).sum()) + 1   # 1 = the quietest hour of the window that day
            rows.append({"date": day.date(), "window": f"{start:02d}-{end:02d}", "day_type": r.day_type,
                         "advised_hour": best_h, "avoid_hour": worst_h, "actual_advised": int(hours[best_h]),
                         "actual_avoid": int(hours[worst_h]), "actual_window_mean": float(hours.mean()),
                         "actual_quietest": int(hours.min()), "advised_rank": rank, "hours_in_window": len(hours)})
    bt = pd.DataFrame(rows)
    bt.to_csv(C.RESULTS_DIR / "recommendation_backtest.csv", index=False)
    summary = bt.groupby(["window", "day_type"]).apply(lambda d: pd.Series({
        "days": len(d),
        "advised_beats_avoid_pct": 100 * (d.actual_advised < d.actual_avoid).mean(),
        "actual_reduction_vs_avoid_pct": 100 * (1 - d.actual_advised.sum() / d.actual_avoid.sum()),
        "actual_reduction_vs_window_mean_pct": 100 * (1 - d.actual_advised.sum() / d.actual_window_mean.sum()),
        "advised_in_3_quietest_pct": 100 * (d.advised_rank <= 3).mean(),
        "excess_over_quietest_hour": (d.actual_advised - d.actual_quietest).mean(),
    }), include_groups=False).round(1).reset_index()
    summary.to_csv(C.RESULTS_DIR / "recommendation_backtest_summary.csv", index=False)
    for r in summary.itertuples():
        logger.info("Backtest %s %s (%d days): advised hour quieter than avoid hour on %.0f%% of days; actual traffic "
                    "%.0f%% lower than the avoid hour and %.0f%% below the window average", r.day_type, r.window,
                    r.days, r.advised_beats_avoid_pct, r.actual_reduction_vs_avoid_pct,
                    r.actual_reduction_vs_window_mean_pct)
    return summary


def build_recommendation_table(rec: TravelTimeRecommender) -> pd.DataFrame:
    """Pre-computed lookup of the best 1-hour window per day type and weather, for two travel windows:
    the full day (06:00-21:59) and business hours (09:00-15:59, for trips that cannot move to the edges)."""
    rows = []
    for earliest, latest in ((6, 21), (9, 15)):
        for day_type in ("weekday", "weekend", "holiday"):
            for weather in ("Clear", "Clouds", "Rain", "Snow", "Mist"):
                r = rec.recommend(day_type=day_type, weather=weather, earliest=earliest, latest=latest)
                rows.append({"search_window": r.window, "day_type": day_type, "weather": weather, "best_window": r.best_window,
                             "best_volume": r.best_expected_volume, "best_category": r.best_category,
                             "worst_window": r.worst_window, "worst_volume": r.worst_expected_volume,
                             "reduction_pct": r.reduction_pct})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Recommend low-traffic travel windows on I-94 westbound")
    p.add_argument("--day-type", default="weekday", choices=["weekday", "weekend", "holiday"])
    p.add_argument("--date", help="YYYY-MM-DD (overrides --day-type)")
    p.add_argument("--weather", default="Clear")
    p.add_argument("--temp", type=float, default=None, help="forecast temperature in C")
    p.add_argument("--earliest", type=int, default=6)
    p.add_argument("--latest", type=int, default=20)
    p.add_argument("--duration", type=int, default=1)
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    p.add_argument("--build-table", action="store_true", help="write results/recommendation_table.csv")
    args = p.parse_args(argv)
    C.setup_logging(C.RESULTS_DIR / "logs" / "recommender.log", console_level=logging.WARNING)
    try:
        rec = TravelTimeRecommender()
        if args.build_table:
            table = build_recommendation_table(rec)
            table.to_csv(C.RESULTS_DIR / "recommendation_table.csv", index=False)
            logger.info("Saved recommendation table (%d scenarios)", len(table))
            examples = [rec.recommend("weekday", earliest=6, latest=20),
                        rec.recommend("weekday", earliest=9, latest=15),
                        rec.recommend("weekday", weather="Snow", earliest=6, latest=10),
                        rec.recommend("weekend", earliest=8, latest=20, duration=2),
                        rec.recommend(date="2018-10-15", weather="Rain", temp_c=8, earliest=15, latest=19)]
            (C.RESULTS_DIR / "recommendation_examples.json").write_text(
                json.dumps([asdict(e) | {"hourly": None} for e in examples], indent=2), encoding="utf-8")
            for e in examples:
                print(e.message)
            print("\nBacktest on 2018 (actual traffic):")
            print(backtest_recommendations().to_string(index=False))
            return 0
        if args.weather not in {"Clear", "Clouds", "Rain", "Drizzle", "Snow", "Mist", "Fog", "Haze", "Thunderstorm",
                                "Smoke", "Squall"}:
            raise ValueError(f"Unknown weather '{args.weather}'")
        r = rec.recommend(args.day_type, args.date, args.weather, args.temp, args.earliest, args.latest, args.duration)
    except ValueError as exc:
        logger.error("Invalid request: %s", exc)
        return 2
    print(json.dumps(asdict(r), indent=2) if args.json else r.message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
