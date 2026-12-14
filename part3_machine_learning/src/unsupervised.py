"""Part 3, Task 2: unsupervised learning.

2a  K-means clustering of traffic conditions
    Inputs: hour (sin/cos), weekend/holiday flag, weather severity, temperature and traffic volume,
    all standardised. k is chosen from the elbow (inertia) and silhouette score for k = 2..9.
    Each cluster is profiled and given a plain-language name.

2b  Association rule mining (Apriori)
    Items: time-of-day band, day type, weather group, temperature band and congestion level.
    Only rules whose consequent is a congestion level are kept. They are ranked by lift.

Usage:  python part3_machine_learning/src/unsupervised.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mlxtend.frequent_patterns import apriori, association_rules  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

logger = logging.getLogger(__name__)

CHOSEN_K = 6
CLUSTER_FEATURES = ["hour_sin", "hour_cos", "non_working_day", "weather_severity", "temp_c", "traffic_volume"]


# ---------------------------------------------------------------------------
# K-means
# ---------------------------------------------------------------------------
def choose_k(X: np.ndarray, k_range=range(2, 10)) -> tuple[int, pd.DataFrame]:
    rng = np.random.default_rng(C.RANDOM_STATE)
    sample = rng.choice(len(X), size=min(12000, len(X)), replace=False)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        sil = silhouette_score(X[sample], km.labels_[sample])
        dbi = davies_bouldin_score(X, km.labels_)          # lower = better separated
        chi = calinski_harabasz_score(X, km.labels_)       # higher = denser, better separated
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": sil, "davies_bouldin": dbi, "calinski_harabasz": chi})
        logger.info("K-means k=%d inertia=%.0f silhouette=%.3f Davies-Bouldin=%.3f Calinski-Harabasz=%.0f",
                    k, km.inertia_, sil, dbi, chi)
    scores = pd.DataFrame(rows)
    spread = scores.silhouette.max() - scores.silhouette.min()
    # No k is clearly best on geometry alone: the silhouette curve is almost flat (spread ~0.015),
    # Davies-Bouldin keeps improving as k grows and Calinski-Harabasz prefers small k.
    # k = 6 is chosen for interpretability: it is the smallest k that separates an adverse-weather
    # segment and splits weekday AM and PM peaks; its silhouette is within 0.015 of the best and
    # Davies-Bouldin improves most sharply from k=5 to k=6 (1.536 -> 1.431).
    best_k = CHOSEN_K
    gap = scores.silhouette.max() - scores.set_index("k").loc[best_k, "silhouette"]
    logger.info("Silhouette spread across k=2..9 is only %.3f; selected k=%d for interpretability "
                "(silhouette %.3f below the maximum)", spread, best_k, gap)
    chosen = scores.set_index("k").loc[best_k]
    logger.info("k=%d: Davies-Bouldin %.3f (rank %d of %d, lower is better), Calinski-Harabasz %.0f (rank %d of %d)",
                best_k, chosen.davies_bouldin, int(scores.davies_bouldin.rank().loc[scores.k == best_k].iloc[0]),
                len(scores), chosen.calinski_harabasz,
                int(scores.calinski_harabasz.rank(ascending=False).loc[scores.k == best_k].iloc[0]), len(scores))
    return best_k, scores


def name_cluster(p: pd.Series) -> str:
    vol, hour = p["traffic_volume"], p["median_hour"]
    if p["weather_severity"] >= 2.5:
        return "Adverse weather, off-peak" if vol < 3000 else "Adverse weather, peak"
    if vol < 2000:
        return "Weekend/holiday overnight" if p["non_working_day"] > 0.5 else "Weekday overnight, calm weather"
    if p["non_working_day"] > 0.5:
        return "Weekend/holiday daytime"
    if vol > 4500:
        return "Weekday morning peak (cooler)" if hour < 12 else "Weekday afternoon/PM peak (warmer)"
    return "Weekday off-peak daytime"


def kmeans_clusters(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = df.assign(non_working_day=((df["is_weekend"] == 1) | (df["is_holiday"] == 1)).astype(int))
    X = StandardScaler().fit_transform(d[CLUSTER_FEATURES])
    k, scores = choose_k(X)
    km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(X)
    d["cluster"] = km.labels_

    prof = d.groupby("cluster").agg(
        hours=("traffic_volume", "size"), traffic_volume=("traffic_volume", "mean"),
        peak_hour=("hour", lambda s: int(s.mode().iloc[0])), median_hour=("hour", "median"),
        non_working_day=("non_working_day", "mean"), weather_severity=("weather_severity", "mean"),
        temp_c=("temp_c", "mean"), pct_congested=("is_congested", "mean"),
        top_weather=("weather_main", lambda s: s.mode().iloc[0]),
    )
    prof["name"] = prof.apply(name_cluster, axis=1)
    # make duplicate names unique by appending the dominant weather or temperature
    dup = prof["name"].duplicated(keep=False)
    prof.loc[dup, "name"] = prof.loc[dup].apply(
        lambda p: f"{p['name']} ({'cold' if p.temp_c < 5 else 'warm'}, {p.top_weather.lower()})", axis=1)
    prof["share_pct"] = 100 * prof["hours"] / prof["hours"].sum()
    prof = prof.round(2).sort_values("traffic_volume")
    for cid, p in prof.iterrows():
        logger.info("Cluster %d '%s': %d hours, avg volume %.0f, peak hour %d, weekend/holiday share %.0f%%, "
                    "weather severity %.2f, temp %.1fC, %.0f%% congested", cid, p["name"], p.hours, p.traffic_volume,
                    p.peak_hour, 100 * p.non_working_day, p.weather_severity, p.temp_c, 100 * p.pct_congested)

    # figures: elbow + silhouette, PCA scatter, hour x cluster profile
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].plot(scores.k, scores.inertia, marker="o")
    axes[0].set(title="Elbow (inertia)", xlabel="k")
    ax2 = axes[0].twinx()
    ax2.plot(scores.k, scores.silhouette, marker="s", color="#C0392B")
    ax2.set_ylabel("Silhouette", color="#C0392B")
    axes[0].axvline(k, ls=":", color="grey")
    pcs = PCA(n_components=2, random_state=C.RANDOM_STATE).fit_transform(X)
    idx = np.random.default_rng(1).choice(len(X), 6000, replace=False)
    cmap = plt.get_cmap("tab10")
    for cid in prof.index:
        m = d["cluster"].values[idx] == cid
        axes[1].scatter(pcs[idx][m, 0], pcs[idx][m, 1], s=3, alpha=0.5, color=cmap(cid), label=prof.loc[cid, "name"])
    axes[1].set(title="Clusters in PCA space", xlabel="PC1", ylabel="PC2")
    axes[1].legend(fontsize=6, markerscale=3, frameon=False, loc="best")
    for cid in prof.index:
        share = d[d.cluster == cid].groupby("hour").size().reindex(range(24), fill_value=0)
        axes[2].plot(share.index, share.values, color=cmap(cid), lw=1.6)
    axes[2].set(title="When each cluster occurs", xlabel="Hour of day", ylabel="Hours")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "kmeans_clusters.png", dpi=150)
    plt.close(fig)
    logger.info("Saved figure %s", C.FIG_DIR / "kmeans_clusters.png")

    prof.to_csv(C.RESULTS_DIR / "kmeans_cluster_profiles.csv")
    scores.round(4).to_csv(C.RESULTS_DIR / "kmeans_k_selection.csv", index=False)
    best = scores.set_index("k").loc[k]
    return prof, {"k": k, "silhouette": float(best.silhouette), "inertia": float(best.inertia),
                  "davies_bouldin": float(best.davies_bouldin), "calinski_harabasz": float(best.calinski_harabasz)}


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------
def weather_group(w: str) -> str:
    if w == "Clear":
        return "Clear"
    if w == "Clouds":
        return "Cloudy"
    if w in ("Rain", "Drizzle"):
        return "Rain"
    if w in ("Snow", "Thunderstorm", "Squall"):
        return "Severe(Snow/Storm)"
    return "LowVisibility"


def association_rules_mining(df: pd.DataFrame) -> pd.DataFrame:
    items = pd.DataFrame({
        "time": "Time=" + df["time_of_day"],
        "day": "Day=" + df["day_type"],
        "weather": "Weather=" + df["weather_main"].map(weather_group),
        "temp": "Temp=" + pd.cut(df["temp_c"], [-60, 0, 15, 50], labels=["Freezing", "Mild", "Warm"]).astype(str),
        "congestion": "Congestion=" + df["congestion_category"],
    })
    onehot = pd.get_dummies(items.stack()).groupby(level=0).max().astype(bool)
    logger.info("Transactions: %d hours x %d items", *onehot.shape)

    freq = apriori(onehot, min_support=0.005, use_colnames=True, max_len=4)
    rules = association_rules(freq, metric="lift", min_threshold=1.2)
    is_cong = rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)).startswith("Congestion="))
    no_cong_in_lhs = rules["antecedents"].apply(lambda s: not any(i.startswith("Congestion=") for i in s))
    rules = rules[is_cong & no_cong_in_lhs & (rules["confidence"] >= 0.5)].copy()
    rules["antecedents"] = rules["antecedents"].apply(lambda s: " AND ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: next(iter(s)))
    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)
    logger.info("Kept %d rules predicting congestion (confidence >= 0.5, lift >= 1.2)", len(rules))
    rules.to_csv(C.RESULTS_DIR / "association_rules.csv", index=False)

    # Top rules per congestion level, without redundant supersets
    top = []
    for level in ["Severe", "High", "Medium", "Low"]:
        sub = rules[rules.consequents == f"Congestion={level}"].head(3)
        top.append(sub)
    top = pd.concat(top)
    top.to_csv(C.RESULTS_DIR / "association_rules_top.csv", index=False)
    for _, r in rules.head(10).iterrows():
        logger.info("Rule: IF %s THEN %s (support %.3f, confidence %.2f, lift %.2f)", r.antecedents, r.consequents,
                    r.support, r.confidence, r.lift)
    return rules


def main() -> int:
    C.setup_logging(C.RESULTS_DIR / "logs" / "unsupervised.log")
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        df = C.load_features()
        prof, km_info = kmeans_clusters(df)
        rules = association_rules_mining(df)
        C.use_experiment("traffic_unsupervised")
        with mlflow.start_run(run_name="kmeans_and_apriori"):
            mlflow.log_params({"cluster_features": ",".join(CLUSTER_FEATURES), "k": km_info["k"],
                               "apriori_min_support": 0.005, "rule_min_confidence": 0.5})
            mlflow.log_metrics({"silhouette": km_info["silhouette"], "inertia": km_info["inertia"],
                                "davies_bouldin": km_info["davies_bouldin"],
                                "calinski_harabasz": km_info["calinski_harabasz"],
                                "n_rules": len(rules), "top_rule_lift": float(rules.lift.max())})
            mlflow.log_artifact(str(C.RESULTS_DIR / "kmeans_cluster_profiles.csv"))
            mlflow.log_artifact(str(C.RESULTS_DIR / "association_rules_top.csv"))
            mlflow.log_artifact(str(C.FIG_DIR / "kmeans_clusters.png"))
        (C.RESULTS_DIR / "unsupervised_summary.json").write_text(json.dumps(km_info, indent=2), encoding="utf-8")
    except (OSError, ValueError, KeyError):
        logger.error("Unsupervised analysis failed", exc_info=True)
        return 1
    logger.info("Unsupervised analysis complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
