"""Mini Traffic Analytics command-line application (Part 2, Task 4).

Queries the processed dataset written by pipeline.py
(part2_python/output/traffic_features.csv).

Commands
    lookup     --datetime "YYYY-MM-DD HH:MM"         traffic and weather recorded at a given hour
    day        --date YYYY-MM-DD                      hour-by-hour traffic and weather for one day
    peaks      [--day-type weekday|weekend|holiday] [--top N]   busiest hours of the day
    compare    [--hour H]                             weekday vs weekend vs holiday traffic
    best-time  [--day-type ...] [--weather W] [--from H] [--to H] [--duration N]
                                                       recommended low-traffic travel window(s)
    summary    [--year YYYY]                          headline statistics
    interactive                                       guided menu (prompts for every input)

Examples
    python cli_app/traffic_cli.py lookup --datetime "2017-05-10 08:00"
    python cli_app/traffic_cli.py peaks --day-type weekday --top 5
    python cli_app/traffic_cli.py best-time --day-type weekday --from 7 --to 19 --weather Rain

Logging: each invocation is logged (INFO) with its arguments to cli_app.log.
Invalid input (for example a malformed date) is logged as a clear ERROR
message with no raw traceback, and the program exits with status 2.
print() is used only for the answers shown to the user.
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "output" / "traffic_features.csv"
LOG_PATH = HERE / "cli_app.log"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(module)s | %(funcName)s | %(message)s"
DAY_TYPES = ("weekday", "weekend", "holiday", "all")
CONGESTION = 5500


class UserInputError(ValueError):
    """Raised for invalid arguments; reported as a clean ERROR message."""


def setup_logging() -> None:
    fmt = logging.Formatter(LOG_FORMAT)
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler(sys.stderr)      # stderr keeps answers on stdout clean
    console.setLevel(logging.WARNING)
    console.setFormatter(fmt)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console)


# ---------------------------------------------------------------------------
# Data access and validation helpers
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    except FileNotFoundError as exc:
        raise UserInputError(f"Processed data not found at {path}. Run 'python pipeline.py' first.") from exc
    logger.info("Loaded processed data: %d rows x %d columns", *df.shape)
    return df


def parse_datetime(text: str) -> pd.Timestamp:
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H"):
        try:
            return pd.Timestamp(datetime.strptime(text.strip(), fmt))
        except ValueError:
            continue
    raise UserInputError(f"Invalid datetime '{text}'. Use the format YYYY-MM-DD HH:MM, e.g. 2017-05-10 08:00")


def parse_date(text: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(datetime.strptime(text.strip(), "%Y-%m-%d"))
    except ValueError as exc:
        raise UserInputError(f"Invalid date '{text}'. Use the format YYYY-MM-DD, e.g. 2017-05-10") from exc


def check_hour(value: int, name: str) -> int:
    if not 0 <= value <= 23:
        raise UserInputError(f"{name} must be an hour between 0 and 23 (got {value})")
    return value


def filter_day_type(df: pd.DataFrame, day_type: str) -> pd.DataFrame:
    if day_type == "all":
        return df
    return df[df["day_type"].str.lower() == day_type]


def filter_weather(df: pd.DataFrame, weather: str | None) -> pd.DataFrame:
    if weather is None:
        return df
    valid = sorted(df["weather_main"].unique())
    match = [w for w in valid if w.lower() == weather.lower()]
    if not match:
        raise UserInputError(f"Unknown weather '{weather}'. Choose from: {', '.join(valid)}")
    return df[df["weather_main"] == match[0]]


def level(volume: float) -> str:
    if volume > CONGESTION:
        return "HIGH (congested)"
    if volume >= 4500:
        return "MEDIUM"
    return "LOW"


# ---------------------------------------------------------------------------
# Commands (each returns text for the user)
# ---------------------------------------------------------------------------
def cmd_lookup(df: pd.DataFrame, args: argparse.Namespace) -> str:
    ts = parse_datetime(args.datetime).floor("h")
    row = df[df["date_time"] == ts]
    typical = df[(df["day_of_week"] == ts.dayofweek) & (df["hour"] == ts.hour)]["traffic_volume"]
    if row.empty:
        logger.warning("No record for %s (outside coverage or in a sensor gap)", ts)
        return (f"No record for {ts:%A %d %b %Y %H:00}. The sensor has no data for that hour.\n"
                f"Typical volume for a {ts:%A} at {ts:%H}:00: {typical.median():,.0f} vehicles "
                f"(median of {len(typical)} records).")
    r = row.iloc[0]
    return "\n".join([
        f"{ts:%A %d %b %Y, %H:00}",
        f"  Traffic volume : {r.traffic_volume:,} vehicles/hour  [{level(r.traffic_volume)}; quartile class {r.congestion_category}]",
        f"  Typical {ts:%a} {ts:%H}:00 : {typical.median():,.0f} (this hour is {r.traffic_volume - typical.median():+,.0f})",
        f"  Weather        : {r.weather_main} ({r.weather_description}), {r.temp_c:.1f} C, clouds {r.clouds_all}%",
        f"  Rain / snow    : {r.rain_1h} mm / {r.snow_1h} mm",
        f"  Holiday        : {r.holiday}",
    ])


def cmd_day(df: pd.DataFrame, args: argparse.Namespace) -> str:
    day = parse_date(args.date)
    sub = df[df["date_time"].dt.normalize() == day].sort_values("date_time")
    if sub.empty:
        raise UserInputError(f"No data recorded on {day:%Y-%m-%d} (dataset covers 2012-10-02 to 2018-09-30 with gaps)")
    lines = [f"{day:%A %d %b %Y}: {len(sub)} hours recorded, {sub.day_type.iloc[0]}",
             f"{'Hour':>4}  {'Volume':>7}  {'Level':<17}{'Weather':<14}{'Temp C':>7}"]
    for _, r in sub.iterrows():
        lines.append(f"{r.hour:>4}  {r.traffic_volume:>7,}  {level(r.traffic_volume):<17}{r.weather_main:<14}{r.temp_c:>7.1f}")
    lines.append(f"Daily total {sub.traffic_volume.sum():,} | peak {sub.traffic_volume.max():,} at "
                 f"{sub.loc[sub.traffic_volume.idxmax(), 'hour']}:00")
    return "\n".join(lines)


def cmd_peaks(df: pd.DataFrame, args: argparse.Namespace) -> str:
    if args.top < 1 or args.top > 24:
        raise UserInputError("--top must be between 1 and 24")
    sub = filter_day_type(df, args.day_type)
    g = sub.groupby("hour").agg(avg=("traffic_volume", "mean"), pct_cong=("is_congested", "mean"))
    top = g.sort_values("avg", ascending=False).head(args.top)
    lines = [f"Top {args.top} busiest hours ({args.day_type}, {len(sub):,} records)",
             f"{'Rank':>4}  {'Hour':<13}{'Avg volume':>11}  {'% hours congested':>18}"]
    for i, (h, r) in enumerate(top.iterrows(), 1):
        lines.append(f"{i:>4}  {h:02d}:00-{h:02d}:59  {r.avg:>11,.0f}  {r.pct_cong:>17.1%}")
    return "\n".join(lines)


def cmd_compare(df: pd.DataFrame, args: argparse.Namespace) -> str:
    sub = df if args.hour is None else df[df["hour"] == check_hour(args.hour, "--hour")]
    g = sub.groupby("day_type").agg(avg=("traffic_volume", "mean"), median=("traffic_volume", "median"),
                                    peak=("traffic_volume", "max"), pct_cong=("is_congested", "mean"),
                                    hours=("traffic_volume", "size"))
    scope = "all hours" if args.hour is None else f"{args.hour:02d}:00"
    lines = [f"Weekday vs weekend vs holiday traffic ({scope})",
             f"{'Day type':<9}{'Hours':>8}{'Avg':>9}{'Median':>9}{'Max':>8}{'% congested':>13}"]
    for t in ("Weekday", "Weekend", "Holiday"):
        if t in g.index:
            r = g.loc[t]
            lines.append(f"{t:<9}{r['hours']:>8,.0f}{r['avg']:>9,.0f}{r['median']:>9,.0f}{r['peak']:>8,.0f}{r['pct_cong']:>13.1%}")
    if {"Weekday", "Weekend"} <= set(g.index):
        diff = g.loc["Weekday", "avg"] / g.loc["Weekend", "avg"] - 1
        lines.append(f"Weekday traffic is {diff:+.0%} vs weekend on average.")
    return "\n".join(lines)


def cmd_best_time(df: pd.DataFrame, args: argparse.Namespace) -> str:
    start, end = check_hour(args.start, "--from"), check_hour(args.end, "--to")
    if end < start:
        raise UserInputError("--to must be later than or equal to --from")
    if not 1 <= args.duration <= end - start + 1:
        raise UserInputError(f"--duration must be between 1 and {end - start + 1} hours for this window")
    sub = filter_weather(filter_day_type(df, args.day_type), args.weather)
    if len(sub) < 50:
        raise UserInputError("Too few historical records for this combination; relax --weather or --day-type")
    profile = sub.groupby("hour")["traffic_volume"].median().reindex(range(24))
    window = profile.loc[start:end]
    rolling = window.rolling(args.duration).mean().dropna()
    best_end = int(rolling.idxmin())
    best_start = best_end - args.duration + 1
    worst_end = int(rolling.idxmax())
    worst_start = worst_end - args.duration + 1
    ctx = f"{args.day_type} journeys" + (f" in {args.weather.title()} weather" if args.weather else "")
    return "\n".join([
        f"Recommended travel window for {ctx} between {start:02d}:00 and {end:02d}:59:",
        f"  BEST : {best_start:02d}:00-{best_end:02d}:59  typical {rolling.min():,.0f} vehicles/hour [{level(rolling.min())}]",
        f"  AVOID: {worst_start:02d}:00-{worst_end:02d}:59  typical {rolling.max():,.0f} vehicles/hour [{level(rolling.max())}]",
        f"  Travelling in the best window instead of the worst means about {1 - rolling.min() / rolling.max():.0%} fewer vehicles on the road.",
        f"  (Median of {len(sub):,} historical records.)",
    ])


def cmd_summary(df: pd.DataFrame, args: argparse.Namespace) -> str:
    sub = df
    if args.year is not None:
        if args.year not in set(df["year"]):
            raise UserInputError(f"Year must be one of {sorted(df['year'].unique())}")
        sub = df[df["year"] == args.year]
    busiest = sub.groupby("hour")["traffic_volume"].mean().idxmax()
    return "\n".join([
        f"Summary ({args.year or 'all years'})",
        f"  Hours recorded      : {len(sub):,}  ({sub.date_time.min():%Y-%m-%d} to {sub.date_time.max():%Y-%m-%d})",
        f"  Avg traffic volume  : {sub.traffic_volume.mean():,.0f} vehicles/hour (median {sub.traffic_volume.median():,.0f})",
        f"  Congested hours     : {sub.is_congested.mean():.1%} (> {CONGESTION:,} vehicles)",
        f"  Busiest hour of day : {busiest:02d}:00",
        f"  Avg temperature     : {sub.temp_c.mean():.1f} C",
        f"  Most common weather : {sub.weather_main.mode().iloc[0]}",
    ])


COMMANDS = {"lookup": cmd_lookup, "day": cmd_day, "peaks": cmd_peaks, "compare": cmd_compare,
            "best-time": cmd_best_time, "summary": cmd_summary}


EXAMPLES = """examples:
  traffic_cli lookup --datetime "2017-05-10 08:00"
  traffic_cli day --date 2017-07-04
  traffic_cli peaks --day-type weekday --top 5
  traffic_cli compare --hour 8
  traffic_cli best-time --day-type weekday --from 7 --to 19 --weather Snow --duration 2
  traffic_cli summary --year 2017
  traffic_cli interactive          (guided menu: no flags to remember)
"""


def _ask(prompt: str, default: str | None = None) -> str:
    """Prompt in interactive mode; Enter accepts the default shown in brackets."""
    shown = f" [{default}]" if default is not None else ""
    answer = input(f"{prompt}{shown}: ").strip()
    return answer or (default or "")


def _ask_int(prompt: str, default: int | None = None) -> int | None:
    text = _ask(prompt, None if default is None else str(default))
    if text == "":
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise UserInputError(f"'{text}' is not a whole number") from exc


def _ask_day_type(default: str = "weekday") -> str:
    value = _ask("Day type (weekday/weekend/holiday/all)", default).lower()
    if value not in DAY_TYPES:
        raise UserInputError(f"Day type must be one of {', '.join(DAY_TYPES)}")
    return value


MENU = [
    ("1", "Look up one hour", "lookup"), ("2", "Hour-by-hour view of a date", "day"),
    ("3", "Busiest hours", "peaks"), ("4", "Weekday vs weekend vs holiday", "compare"),
    ("5", "Best time to travel", "best-time"), ("6", "Summary statistics", "summary"),
]


def run_interactive(df: pd.DataFrame) -> int:
    """Guided menu for users who prefer not to type command-line flags."""
    print("I-94 Traffic Analytics: interactive mode (Enter accepts the [default], q quits)")
    while True:
        print("\n" + "\n".join(f"  {key}. {label}" for key, label, _ in MENU) + "\n  q. Quit")
        try:
            choice = input("Choose an option: ").strip().lower()
        except EOFError:
            print()
            return 0
        if choice in ("q", "quit", "exit"):
            print("Goodbye.")
            return 0
        command = next((cmd for key, _, cmd in MENU if key == choice), None)
        if command is None:
            logger.error("Invalid menu choice: %r", choice)
            continue
        try:
            if command == "lookup":
                ns = argparse.Namespace(datetime=_ask("Date and hour (YYYY-MM-DD HH:MM)", "2017-05-10 08:00"))
            elif command == "day":
                ns = argparse.Namespace(date=_ask("Date (YYYY-MM-DD)", "2017-07-04"))
            elif command == "peaks":
                ns = argparse.Namespace(day_type=_ask_day_type(), top=_ask_int("How many hours to show", 5))
            elif command == "compare":
                ns = argparse.Namespace(hour=_ask_int("Hour 0-23 (Enter = all hours)"))
            elif command == "best-time":
                day_type = _ask_day_type()
                weather = _ask("Weather (Clear/Clouds/Rain/Snow/..., Enter = any)", "")
                ns = argparse.Namespace(day_type=day_type, weather=weather or None,
                                        start=_ask_int("Earliest hour", 6), end=_ask_int("Latest hour", 20),
                                        duration=_ask_int("Journey length in hours", 1))
            else:
                ns = argparse.Namespace(year=_ask_int("Year (Enter = all years)"))
            logger.info("Interactive command: %s with arguments %s", command, vars(ns))
            print("\n" + COMMANDS[command](df, ns))
        except UserInputError as exc:
            logger.error("Invalid input for '%s': %s", command, exc)
        except EOFError:
            print()
            return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="traffic_cli", description="Query the processed I-94 traffic dataset.",
                                epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="command", required=True)
    s = sp.add_parser("lookup", help="traffic and weather at a specific date/time")
    s.add_argument("--datetime", required=True, help='e.g. "2017-05-10 08:00"')
    s = sp.add_parser("day", help="hour-by-hour traffic and weather for one date")
    s.add_argument("--date", required=True, help="YYYY-MM-DD")
    s = sp.add_parser("peaks", help="identify high-traffic periods")
    s.add_argument("--day-type", choices=DAY_TYPES, default="weekday")
    s.add_argument("--top", type=int, default=5)
    s = sp.add_parser("compare", help="compare weekday, weekend and holiday traffic")
    s.add_argument("--hour", type=int, default=None)
    s = sp.add_parser("best-time", help="recommend low-traffic travel periods")
    s.add_argument("--day-type", choices=DAY_TYPES, default="weekday")
    s.add_argument("--weather", default=None, help="e.g. Clear, Clouds, Rain, Snow")
    s.add_argument("--from", dest="start", type=int, default=6)
    s.add_argument("--to", dest="end", type=int, default=20)
    s.add_argument("--duration", type=int, default=1, help="journey length in whole hours")
    s = sp.add_parser("summary", help="headline statistics")
    s.add_argument("--year", type=int, default=None)
    sp.add_parser("interactive", help="guided menu that asks for each input")
    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:          # argparse already printed usage for bad syntax
        if exc.code not in (0, None):
            logger.error("Invalid command-line syntax: %s", " ".join(argv if argv is not None else sys.argv[1:]))
        return int(exc.code or 0)

    params = {k: v for k, v in vars(args).items() if k != "command"}
    logger.info("Command invoked: %s with arguments %s", args.command, params)
    try:
        df = load_data()
        if args.command == "interactive":
            return run_interactive(df)
        print(COMMANDS[args.command](df, args))
    except UserInputError as exc:
        logger.error("Invalid input for '%s': %s", args.command, exc)
        return 2
    except (KeyError, ValueError, TypeError, OSError) as exc:
        logger.error("Command '%s' failed: %s: %s", args.command, type(exc).__name__, exc)
        return 1
    logger.info("Command %s completed", args.command)
    return 0


if __name__ == "__main__":
    sys.exit(main())
