"""Part 1, Tasks 2 and 3: descriptive statistics, correlation and probability.

Usage:
    python part1_data_analytics/statistics/stats_probability.py

Writes into part1_data_analytics/statistics/results/:
    stats_results.json     every number quoted in the insights report
    stats_results.md       readable tables with interpretation notes
    fig_*.png              supporting charts

The headline figures use the dataset as supplied (48,204 rows), as the task
asks. Because the file repeats an hour when more than one weather condition
was observed, the volume statistics are also shown on one row per hour
(40,575 hours) as a sensitivity check.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RAW_CSV = REPO / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
OUT = HERE / "results"

CONGESTION_THRESHOLD = 5500
HIGH_TEMP_K = 292


def describe(series: pd.Series) -> dict:
    q1, q3 = series.quantile([0.25, 0.75])
    return {
        "n": int(series.size),
        "mean": round(float(series.mean()), 2),
        "median": float(series.median()),
        "std_sample": round(float(series.std(ddof=1)), 2),
        "variance_sample": round(float(series.var(ddof=1)), 2),
        "min": int(series.min()),
        "max": int(series.max()),
        "range": int(series.max() - series.min()),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "coef_of_variation_pct": round(float(series.std() / series.mean() * 100), 1),
        "skewness": round(float(stats.skew(series)), 3),
    }


def correlation(df: pd.DataFrame) -> dict:
    valid = df[df["temp"] > 0]  # 10 rows record an impossible 0 K
    r, p = stats.pearsonr(valid["temp"], valid["traffic_volume"])
    rho, p_s = stats.spearmanr(valid["temp"], valid["traffic_volume"])
    n = len(valid)
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    ci = np.tanh([z - 1.96 * se, z + 1.96 * se])
    # Within-hour correlation: hour of day drives both temperature (warmer in
    # the afternoon) and traffic (commuting), so look at r inside each hour.
    by_hour = {
        int(h): round(float(stats.pearsonr(g["temp"], g["traffic_volume"])[0]), 3)
        for h, g in valid.groupby(valid["dt"].dt.hour)
    }
    return {
        "n_used": n,
        "excluded_zero_kelvin_rows": int((df["temp"] <= 0).sum()),
        "pearson_r": round(float(r), 4),
        "pearson_p_value": float(p),
        "pearson_r_95ci": [round(float(c), 4) for c in ci],
        "r_squared": round(float(r**2), 4),
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": float(p_s),
        "pearson_r_with_zero_kelvin_rows": round(float(df["temp"].corr(df["traffic_volume"])), 4),
        "within_hour_r_median": round(float(np.median(list(by_hour.values()))), 3),
        "within_hour_r_by_hour": by_hour,
    }


def probabilities(df: pd.DataFrame) -> dict:
    cong = df["traffic_volume"] > CONGESTION_THRESHOLD
    clear = df["weather_main"] == "Clear"
    cloudy = df["weather_main"] == "Clouds"
    hot = df["temp"] > HIGH_TEMP_K
    n = len(df)

    p_c, p_clear = cong.mean(), clear.mean()
    p_c_and_clear = (cong & clear).mean()
    res = {
        "n": n,
        "congestion_threshold": CONGESTION_THRESHOLD,
        "P(Congestion)": round(float(p_c), 4),
        "P(Clear)": round(float(p_clear), 4),
        "P(Congestion AND Clear)": round(float(p_c_and_clear), 4),
        "P(Clear | Congestion)": round(float((cong & clear).sum() / cong.sum()), 4),
        "P(Congestion | Clear)": round(float((cong & clear).sum() / clear.sum()), 4),
        "P(High Temp)": round(float(hot.mean()), 4),
        "P(High Temp | Congestion)": round(float((cong & hot).sum() / cong.sum()), 4),
        "P(Congestion | High Temp)": round(float((cong & hot).sum() / hot.sum()), 4),
        "P(Congestion) x P(Clear)": round(float(p_c * p_clear), 4),
    }
    res["independence_gap"] = round(res["P(Congestion AND Clear)"] - res["P(Congestion) x P(Clear)"], 4)
    res["lift_congestion_clear"] = round(float(p_c_and_clear / (p_c * p_clear)), 4)
    res["independent_exact"] = bool(np.isclose(p_c_and_clear, p_c * p_clear, atol=1e-4))

    # chi-square test of independence on the 2x2 table (Congestion x Clear)
    table = pd.crosstab(cong, clear)
    chi2, p_chi, _, _ = stats.chi2_contingency(table)
    res["chi2_congestion_vs_clear"] = round(float(chi2), 2)
    res["chi2_p_value"] = float(p_chi)

    # odds ratio: congestion in Clear vs Clouds, with Woolf 95% CI
    a = int((cong & clear).sum())
    b = int((~cong & clear).sum())
    c = int((cong & cloudy).sum())
    d = int((~cong & cloudy).sum())
    odds_ratio = (a / b) / (c / d)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    res["odds_ratio_table"] = {"clear_congested": a, "clear_not": b, "cloudy_congested": c, "cloudy_not": d}
    res["odds_congestion_clear"] = round(a / b, 4)
    res["odds_congestion_cloudy"] = round(c / d, 4)
    res["odds_ratio_clear_vs_cloudy"] = round(float(odds_ratio), 4)
    res["odds_ratio_95ci"] = [round(float(np.exp(np.log(odds_ratio) + k * 1.96 * se)), 4) for k in (-1, 1)]

    # Confounding check: Mantel-Haenszel odds ratio stratified by hour of day
    sub = df[clear | cloudy].assign(cong=cong, clear=clear)
    num = den = 0.0
    for _, g in sub.groupby(sub["dt"].dt.hour):
        a_h = (g.cong & g.clear).sum()
        b_h = (~g.cong & g.clear).sum()
        c_h = (g.cong & ~g.clear).sum()
        d_h = (~g.cong & ~g.clear).sum()
        n_h = len(g)
        num += a_h * d_h / n_h
        den += b_h * c_h / n_h
    res["odds_ratio_clear_vs_cloudy_adjusted_for_hour"] = round(float(num / den), 4)

    # share of Clear observations by period: Clear skies are logged most at night
    hour = df["dt"].dt.hour
    res["P(Clear | 00-05h)"] = round(float(clear[hour < 6].mean()), 4)
    res["P(Clear | 07-08h and 16-17h)"] = round(float(clear[hour.isin([7, 8, 16, 17])].mean()), 4)
    res["P(Congestion | hour 7-8 and 16-17, weekday)"] = round(
        float(cong[hour.isin([7, 8, 16, 17]) & (df["dt"].dt.dayofweek < 5)].mean()), 4
    )
    res["P(Congestion | weekend)"] = round(float(cong[df["dt"].dt.dayofweek >= 5].mean()), 4)
    return res


def weather_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("weather_main")["traffic_volume"]
    t = pd.DataFrame({"hours": g.size(), "avg_volume": g.mean().round(1)})
    t["p_congestion"] = df.assign(c=df["traffic_volume"] > CONGESTION_THRESHOLD).groupby("weather_main")["c"].mean().round(4)
    return t.sort_values("avg_volume", ascending=False)


def make_figures(df: pd.DataFrame, desc: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(df["traffic_volume"], bins=60, color="#4C72B0", alpha=0.85)
    for x, lab, col in [(desc["mean"], "mean", "#C44E52"), (desc["median"], "median", "#55A868"),
                        (CONGESTION_THRESHOLD, "congestion > 5,500", "#8172B2")]:
        ax.axvline(x, color=col, ls="--", lw=1.4, label=f"{lab} ({x:,.0f})")
    ax.set(xlabel="Hourly traffic volume (vehicles)", ylabel="Hours", title="Distribution of hourly traffic volume")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_volume_distribution.png", dpi=150)
    plt.close(fig)

    valid = df[df["temp"] > 0]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    hb = ax.hexbin(valid["temp"] - 273.15, valid["traffic_volume"], gridsize=45, cmap="viridis", mincnt=1)
    fig.colorbar(hb, ax=ax, label="Hours")
    ax.set(xlabel="Temperature (°C)", ylabel="Hourly traffic volume", title="Temperature vs traffic volume (r = 0.13)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_temp_vs_volume.png", dpi=150)
    plt.close(fig)

    hour = df["dt"].dt.hour
    share = df.assign(h=hour, clear=df["weather_main"].eq("Clear")).groupby("h")["clear"].mean()
    vol = df.assign(h=hour).groupby("h")["traffic_volume"].mean()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(vol.index, vol.values, color="#B0C4DE", label="Avg traffic volume")
    ax.set(xlabel="Hour of day", ylabel="Avg traffic volume")
    ax2 = ax.twinx()
    ax2.plot(share.index, share.values * 100, color="#C44E52", marker="o", ms=3, label="% hours 'Clear'")
    ax2.set_ylabel("% of hours logged as Clear")
    ax.set_title("Clear skies are logged mostly at night, when traffic is low")
    fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.92), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_clear_share_by_hour.png", dpi=150)
    plt.close(fig)
    logger.info("Saved 3 figures to %s", OUT)


def to_markdown(results: dict, wt: pd.DataFrame) -> str:
    d, dd, c, p = results["descriptive_raw"], results["descriptive_one_row_per_hour"], results["correlation"], results["probability"]
    lines = [
        "# Part 1: statistics and probability results\n",
        "## Task 2.1 Traffic volume statistics\n",
        "| Statistic | All rows (n = 48,204) | One row per hour (n = 40,575) |",
        "|---|---|---|",
    ]
    for k in ["mean", "median", "std_sample", "variance_sample", "min", "max", "range", "q1", "q3", "iqr",
              "coef_of_variation_pct", "skewness"]:
        lines.append(f"| {k} | {d[k]:,} | {dd[k]:,} |")
    lines += [
        "\n## Task 2.2 Correlation: temperature vs traffic volume\n",
        f"- Pearson r = **{c['pearson_r']}** (95% CI {c['pearson_r_95ci']}), p = {c['pearson_p_value']:.2e}, R² = {c['r_squared']}",
        f"- Spearman rho = {c['spearman_rho']}",
        f"- {c['excluded_zero_kelvin_rows']} rows with temp = 0 K excluded (r including them = {c['pearson_r_with_zero_kelvin_rows']})",
        f"- Median within-hour r = {c['within_hour_r_median']} (correlation inside a single hour of the day)",
        "\n## Task 3 Probability (congestion = volume > 5,500)\n",
        "| Quantity | Value |", "|---|---|",
    ]
    for k, v in p.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            lines.append(f"| {k} | {v:,} |" if isinstance(v, int) else f"| {k} | {v} |")
    lines += [f"| independent (P(A∩B) = P(A)P(B))? | {p['independent_exact']} |",
              f"| odds ratio 95% CI | {p['odds_ratio_95ci']} |",
              "\n## Average traffic and congestion probability by weather\n", wt.to_markdown()]
    return "\n".join(lines)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(module)s | %(message)s")
    OUT.mkdir(exist_ok=True)
    try:
        df = pd.read_csv(RAW_CSV)
    except (OSError, pd.errors.ParserError):
        logger.error("Could not read %s", RAW_CSV, exc_info=True)
        return 1
    df["dt"] = pd.to_datetime(df["date_time"])
    logger.info("Loaded %d rows x %d columns", *df.shape)

    hourly = df.drop_duplicates("date_time")
    results = {
        "descriptive_raw": describe(df["traffic_volume"]),
        "descriptive_one_row_per_hour": describe(hourly["traffic_volume"]),
        "correlation": correlation(df),
        "probability": probabilities(df),
    }
    wt = weather_table(df)
    results["weather_table"] = wt.reset_index().to_dict(orient="records")
    (OUT / "stats_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (OUT / "stats_results.md").write_text(to_markdown(results, wt), encoding="utf-8")
    make_figures(df, results["descriptive_raw"])
    logger.info("Statistics written to %s", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
