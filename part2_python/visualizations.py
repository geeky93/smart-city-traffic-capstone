"""Matplotlib visualisations of traffic patterns (Part 2, Task 3).

make_all_figures(features_df, out_dir) saves six PNG figures and logs the
path of each one. Short interpretations are in README.md and the Part 2 report.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: figures are only written to disk
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

PALETTE = {"Weekday": "#2F5D8A", "Weekend": "#E07B39", "Holiday": "#6A9F58"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
})


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    try:
        shown = path.resolve().relative_to(Path(__file__).resolve().parent)
    except ValueError:
        shown = path
    logger.info("Figure saved: %s", shown.as_posix())
    return path


def hourly_profile(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    for day_type, g in df.groupby("day_type"):
        stats = g.groupby("hour")["traffic_volume"].agg(["mean", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75)])
        stats.columns = ["mean", "q1", "q3"]
        ax.plot(stats.index, stats["mean"], marker="o", ms=3, lw=2, color=PALETTE[day_type],
                label=f"{day_type} (n={g['date'].nunique():,} days)")
        ax.fill_between(stats.index, stats["q1"], stats["q3"], color=PALETTE[day_type], alpha=0.12)
    ax.axhline(5500, color="grey", ls=":", lw=1)
    ax.text(19.2, 5600, "congestion threshold (5,500)", fontsize=7, color="grey")
    ax.set(xlabel="Hour of day", ylabel="Vehicles per hour", xticks=range(0, 24, 2),
           title="Traffic demand by hour: weekday commuter peaks vs weekend midday plateau")
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, out / "fig01_hourly_profile_by_day_type.png")


def hour_weekday_heatmap(df: pd.DataFrame, out: Path) -> Path:
    pivot = df.pivot_table(index="day_of_week", columns="hour", values="traffic_volume", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(0, 24, 2), range(0, 24, 2))
    ax.set(xlabel="Hour of day", title="Average traffic volume by day of week and hour")
    fig.colorbar(im, ax=ax, label="Avg vehicles / hour", shrink=0.9)
    return _save(fig, out / "fig02_heatmap_day_hour.png")


def volume_distribution(df: pd.DataFrame, out: Path) -> Path:
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(df["traffic_volume"], bins=70, color="#7A9CC6", edgecolor="white", lw=0.3)
    for v, lab in [(q1, "Q1"), (q2, "Median"), (q3, "Q3")]:
        ax.axvline(v, color="#333", ls="--", lw=1)
        ax.text(v + 40, ax.get_ylim()[1] * 0.92, f"{lab}\n{v:,.0f}", fontsize=7)
    ax.axvline(5500, color="#C0392B", lw=1.5)
    ax.text(5550, ax.get_ylim()[1] * 0.6, "Part 1 congestion\n> 5,500", fontsize=7, color="#C0392B")
    ax.set(ylabel="Number of hours", title="Multi-modal distribution: night-time, shoulder and daytime modes")
    ax.set_xlabel("Vehicles per hour  (quartile classes Low / Medium / High / Severe shown below the axis)", labelpad=20)
    for i, (lo, hi, lab) in enumerate([(0, q1, "Low"), (q1, q2, "Medium"), (q2, q3, "High"), (q3, 7300, "Severe")]):
        ax.annotate(lab, xy=((lo + hi) / 2, 0), xytext=(0, -26), textcoords="offset points", ha="center",
                    fontsize=7, color="#555", annotation_clip=False)
    return _save(fig, out / "fig03_volume_distribution_quartiles.png")


def weather_impact(df: pd.DataFrame, out: Path) -> Path:
    """Compare all hours with weekday daytime only, which removes the time-of-day confounder."""
    order = df.groupby("weather_main")["traffic_volume"].size().sort_values(ascending=False).index
    order = [w for w in order if (df["weather_main"] == w).sum() >= 100]
    daytime = df[(df["day_type"] == "Weekday") & df["hour"].between(7, 18)]
    a = df.groupby("weather_main")["traffic_volume"].mean().reindex(order)
    b = daytime.groupby("weather_main")["traffic_volume"].mean().reindex(order)
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(x - 0.2, a, 0.4, color="#B8C7DA", label="All hours")
    ax.bar(x + 0.2, b, 0.4, color="#2F5D8A", label="Weekday 07:00-18:59 only")
    ax.set_xticks(x, order, rotation=0)
    ax.set(ylabel="Avg vehicles / hour",
           title="Weather vs traffic: most of the raw gap disappears once time of day is held fixed")
    ax.set_ylim(0, 6600)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    for xi, v in zip(x, b):
        ax.text(xi + 0.2, v + 50, f"{v:,.0f}", ha="center", fontsize=6.5)
    return _save(fig, out / "fig04_weather_impact.png")


def temperature_vs_traffic(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
    sample = df.sample(min(8000, len(df)), random_state=42)
    axes[0].scatter(sample["temp_c"], sample["traffic_volume"], s=3, alpha=0.25, color="#2F5D8A")
    axes[0].set(xlabel="Temperature (°C)", ylabel="Vehicles per hour",
                title=f"All hours (r = {df['temp_c'].corr(df['traffic_volume']):.2f})")
    bins = np.arange(-30, 40, 5)
    for label, mask, col in [("Weekday 07-18h", (df["day_type"] == "Weekday") & df["hour"].between(7, 18), "#2F5D8A"),
                             ("Night 00-05h", df["hour"] <= 5, "#888888")]:
        g = df[mask].groupby(pd.cut(df.loc[mask, "temp_c"], bins), observed=True)["traffic_volume"].agg(["mean", "size"])
        g = g[g["size"] >= 30]
        axes[1].plot([iv.mid for iv in g.index], g["mean"], marker="o", ms=3, color=col, label=label)
    axes[1].set(xlabel="Temperature (°C, 5° bins)", ylabel="Avg vehicles / hour", title="Binned means within comparable hours")
    axes[1].legend(frameon=False)
    return _save(fig, out / "fig05_temperature_vs_traffic.png")


def congestion_over_time(df: pd.DataFrame, out: Path) -> Path:
    monthly = df.set_index("date_time").resample("MS").agg(
        avg_volume=("traffic_volume", "mean"), pct_congested=("is_congested", "mean"), hours=("traffic_volume", "size")
    )
    monthly.loc[monthly["hours"] < 200, ["avg_volume", "pct_congested"]] = np.nan  # too little data
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(monthly.index, monthly["avg_volume"], color="#2F5D8A", lw=1.8, label="Avg vehicles / hour")
    ax.set_ylabel("Avg vehicles / hour")
    ax2 = ax.twinx()
    ax2.plot(monthly.index, monthly["pct_congested"] * 100, color="#C0392B", lw=1.2, alpha=0.8,
             label="% hours congested (> 5,500)")
    ax2.set_ylabel("% hours congested")
    ax2.spines["right"].set_visible(True)
    ax.axvspan(pd.Timestamp("2014-08-08"), pd.Timestamp("2015-06-11"), color="#999", alpha=0.15)
    ax.text(pd.Timestamp("2014-09-01"), ax.get_ylim()[0] + 60, "sensor gap", fontsize=7, color="#555")
    ax.set_title("Monthly traffic and congestion share, Oct 2012 to Sep 2018")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower left", fontsize=7)
    return _save(fig, out / "fig06_monthly_congestion_trend.png")


def make_all_figures(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    logger.info("Creating figures in %s", out_dir)
    makers = [hourly_profile, hour_weekday_heatmap, volume_distribution, weather_impact,
              temperature_vs_traffic, congestion_over_time]
    saved = []
    for make in makers:
        try:
            saved.append(make(df, out_dir))
        except (ValueError, KeyError, OSError):
            logger.error("Figure %s could not be created", make.__name__, exc_info=True)
    if len(saved) < len(makers):
        logger.warning("Only %d of %d figures were produced", len(saved), len(makers))
    return saved
