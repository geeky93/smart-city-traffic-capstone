"""Part 3, Tasks 6.4 and 6.5: model monitoring and alerting.

Simulation: the champion regressor was trained on data up to Dec 2017, so each month of 2018 is
treated as a production batch. Every batch is checked for

  1. Prediction error drift   MAE of the batch vs the expected MAE from the hold-out evaluation.
                              ALERT if MAE > 1.25 x expected (25% degradation).
  2. Feature distribution drift
       temp_c                 PSI vs the SAME calendar month in the training years (a seasonal
                              reference, so January is not flagged just for being cold)
       weather_main           PSI on category shares vs the same calendar month
       traffic_volume         PSI of actual volumes (target/concept drift)
                              ALERT if PSI exceeds a calibrated threshold: the 95th percentile of
                              the PSI seen when one training year's month is compared with the
                              same month in the other training years (normal year-to-year
                              variation), with the common 0.25 rule of thumb as a floor

Three synthetic stress scenarios check that the alerts fire:
  S1 sensor degradation       30% of Sep-2018 hours under-count by 35%
  S2 heatwave                 Jul-2018 temperatures shifted +8 C
  S3 weather-feed change      the provider relabels every 'Clouds' hour as 'Clear' in Aug 2018

Outputs (monitoring/): monitoring_report.csv, monitoring_status.json and monitoring_dashboard.html
(a self-contained PASS/ALERT dashboard). Each ALERT is also logged at WARNING level.

Usage:  python part3_machine_learning/monitoring/monitor.py
"""
from __future__ import annotations

import base64
import io
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import common as C  # noqa: E402

logger = logging.getLogger(__name__)

MAE_RATIO_ALERT = 1.25
PSI_ALERT = 0.25


def psi_numeric(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-4)
    return float(np.sum((c - r) * np.log(c / r)))


def calibrate_psi_thresholds(train: pd.DataFrame) -> dict:
    """Learn how much a month normally differs from the same month in other years."""
    hist = {"psi_temp_c": [], "psi_weather": [], "psi_volume": []}
    years = train.date_time.dt.year
    for (yr, mo), cur in train.groupby([years, train.month]):
        if len(cur) < 500:          # skip partial months (coverage gaps)
            continue
        ref = train[(train.month == mo) & (years != yr)]
        hist["psi_temp_c"].append(psi_numeric(ref["temp_c"], cur["temp_c"]))
        hist["psi_weather"].append(psi_categorical(ref["weather_main"], cur["weather_main"]))
        hist["psi_volume"].append(psi_numeric(ref[C.REG_TARGET], cur[C.REG_TARGET]))
    th = {k: round(max(PSI_ALERT, float(np.percentile(v, 95))), 3) for k, v in hist.items()}
    logger.info("Calibrated PSI alert thresholds from %d historical month comparisons: %s", len(hist["psi_temp_c"]), th)
    return th


def check_batch(name: str, batch: pd.DataFrame, train: pd.DataFrame, model, expected_mae: float,
                psi_th: dict) -> dict:
    month = int(batch["month"].mode().iloc[0])
    ref = train[train["month"] == month]
    pred = model.predict(batch[C.FEATURES])
    mae = float(np.mean(np.abs(batch[C.REG_TARGET] - pred)))
    res = {
        "batch": name, "rows": len(batch), "mae": round(mae, 1), "expected_mae": round(expected_mae, 1),
        "mae_ratio": round(mae / expected_mae, 3),
        "psi_temp_c": round(psi_numeric(ref["temp_c"], batch["temp_c"]), 3),
        "psi_weather": round(psi_categorical(ref["weather_main"], batch["weather_main"]), 3),
        "psi_volume": round(psi_numeric(ref[C.REG_TARGET], batch[C.REG_TARGET]), 3),
        "mean_bias": round(float(np.mean(pred - batch[C.REG_TARGET])), 1),
    }
    reasons = []
    if res["mae_ratio"] > MAE_RATIO_ALERT:
        reasons.append(f"prediction error drift: MAE {mae:.0f} is {res['mae_ratio']:.2f}x expected")
    for key, label in (("psi_temp_c", "temperature"), ("psi_weather", "weather mix"), ("psi_volume", "traffic volume")):
        if res[key] > psi_th[key]:
            reasons.append(f"{label} distribution drift (PSI {res[key]:.2f} > {psi_th[key]:.2f})")
    res["status"] = "ALERT" if reasons else "PASS"
    res["reason"] = "; ".join(reasons) if reasons else "within thresholds"
    if reasons:
        logger.warning("ALERT %s: %s. Requires investigation", name, res["reason"])
    else:
        logger.info("PASS  %s: MAE %.0f (ratio %.2f), PSI temp %.2f weather %.2f volume %.2f", name, mae,
                    res["mae_ratio"], res["psi_temp_c"], res["psi_weather"], res["psi_volume"])
    return res


def scenarios(test: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    rng = np.random.default_rng(C.RANDOM_STATE)
    s1 = test[test.date_time.dt.month == 9].copy()
    hit = rng.random(len(s1)) < 0.30
    s1.loc[hit, C.REG_TARGET] = (s1.loc[hit, C.REG_TARGET] * 0.65).round()
    s2 = test[test.date_time.dt.month == 7].copy()
    s2["temp_c"] = s2["temp_c"] + 8
    s3 = test[test.date_time.dt.month == 8].copy()
    clouds = s3["weather_main"] == "Clouds"
    s3.loc[clouds, "weather_main"] = "Clear"
    s3.loc[clouds, "wx_Clouds"], s3.loc[clouds, "wx_Clear"] = 0, 1
    s3.loc[clouds, "weather_severity"] = 0
    return [("S1 sensor degradation (Sep-18)", s1), ("S2 heatwave +8C (Jul-18)", s2),
            ("S3 weather feed relabel (Aug-18)", s3)]


def render_dashboard(report: pd.DataFrame, path: Path, psi_th: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    real = report[report.batch_type == "production"]
    axes[0].bar(real.batch, real.mae, color=["#C0392B" if s == "ALERT" else "#2E8B57" for s in real.status])
    axes[0].axhline(real.expected_mae.iloc[0] * MAE_RATIO_ALERT, ls="--", color="#C0392B", lw=1, label="alert threshold")
    axes[0].axhline(real.expected_mae.iloc[0], ls=":", color="grey", lw=1, label="expected MAE")
    axes[0].set(title="Monthly prediction error (2018 batches)", ylabel="MAE (vehicles/hour)")
    axes[0].tick_params(axis="x", rotation=45, labelsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    psi = report.set_index("batch")[["psi_temp_c", "psi_weather", "psi_volume"]]
    ratio = psi / pd.Series(psi_th)
    im = axes[1].imshow(ratio.values.T, aspect="auto", cmap="RdYlGn_r", vmin=0, vmax=2)
    for (i, j), v in np.ndenumerate(ratio.values.T):
        axes[1].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6)
    axes[1].set_yticks(range(3), ["temperature", "weather mix", "volume"])
    axes[1].set_xticks(range(len(psi)), [b.split(" (")[0][:16] for b in psi.index], rotation=60, fontsize=6)
    axes[1].set_title("Feature drift: PSI / alert threshold (>= 1.0 = alert)")
    fig.colorbar(im, ax=axes[1], shrink=0.8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    fig.savefig(C.FIG_DIR / "monitoring_dashboard.png", dpi=130)
    plt.close(fig)
    img = base64.b64encode(buf.getvalue()).decode()

    n_alert = int((report.status == "ALERT").sum())
    overall = "ALERT" if (report[report.batch_type == "production"].status == "ALERT").any() else "PASS"
    rows = "".join(
        f"<tr><td>{r.batch}</td><td>{r.batch_type}</td><td>{r.rows}</td><td>{r.mae:.0f}</td><td>{r.mae_ratio:.2f}</td>"
        f"<td>{r.psi_temp_c:.2f}</td><td>{r.psi_weather:.2f}</td><td>{r.psi_volume:.2f}</td>"
        f"<td><span class='b {r.status}'>{'PASS / Normal' if r.status == 'PASS' else 'ALERT / Investigate'}</span></td>"
        f"<td>{r.reason}</td></tr>" for r in report.itertuples())
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Traffic model monitoring</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222;max-width:1200px}}
h1{{font-size:20px;margin-bottom:4px}} .sub{{color:#666;font-size:13px;margin-bottom:16px}}
.overall{{display:inline-block;padding:10px 18px;border-radius:6px;font-weight:700;color:#fff;margin:8px 0 16px}}
.overall.PASS{{background:#2E8B57}} .overall.ALERT{{background:#C0392B}}
table{{border-collapse:collapse;width:100%;font-size:12.5px}} th,td{{border-bottom:1px solid #ddd;padding:6px 8px;text-align:left}}
th{{background:#f4f6f8}} .b{{padding:2px 8px;border-radius:10px;color:#fff;font-weight:600;white-space:nowrap}}
.b.PASS{{background:#2E8B57}} .b.ALERT{{background:#C0392B}} img{{max-width:100%;margin:12px 0}}</style></head><body>
<h1>Traffic volume model: monitoring dashboard</h1>
<div class="sub">Model: traffic_volume_regressor@champion | generated {datetime.now():%Y-%m-%d %H:%M} |
thresholds: MAE &gt; {MAE_RATIO_ALERT:.2f}x expected; PSI temperature &gt; {psi_th['psi_temp_c']},
weather &gt; {psi_th['psi_weather']}, volume &gt; {psi_th['psi_volume']} (95th percentile of normal year-to-year variation)</div>
<div class="overall {overall}">Production system status: {'PASS / Normal' if overall == 'PASS' else 'ALERT / Requires investigation'}</div>
<div class="sub">{n_alert} of {len(report)} batches raised an alert ({(report.batch_type == 'stress test').sum()} are synthetic stress tests that should alert).</div>
<img src="data:image/png;base64,{img}" alt="monitoring charts">
<table><tr><th>Batch</th><th>Type</th><th>Rows</th><th>MAE</th><th>MAE ratio</th><th>PSI temp</th><th>PSI weather</th>
<th>PSI volume</th><th>Status</th><th>Reason</th></tr>{rows}</table></body></html>"""
    path.write_text(html, encoding="utf-8")
    logger.info("Dashboard written to %s", path)


def main() -> int:
    C.setup_logging(C.RESULTS_DIR / "logs" / "monitoring.log")
    try:
        df = C.load_features()
        train, test = C.time_split(df)
        model = joblib.load(C.MODELS_DIR / "regressor_champion.joblib")
        registry = json.loads((C.MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))
        champ = registry["regression"]["champion"]
        expected = next(v for v in registry["regression"]["versions"] if v["model"] == champ)["mae"]
        logger.info("Monitoring %s; expected MAE %.1f from the hold-out evaluation", champ, expected)

        psi_th = calibrate_psi_thresholds(train)
        rows = []
        for period, batch in test.groupby(test.date_time.dt.to_period("M")):
            rows.append({**check_batch(str(period), batch, train, model, expected, psi_th), "batch_type": "production"})
        for name, batch in scenarios(test):
            rows.append({**check_batch(name, batch, train, model, expected, psi_th), "batch_type": "stress test"})
        report = pd.DataFrame(rows)
        report.to_csv(HERE / "monitoring_report.csv", index=False)
        prod = report[report.batch_type == "production"]
        status = {"generated": datetime.now().isoformat(timespec="seconds"), "model": f"{champ} (@champion)",
                  "overall_production_status": "ALERT" if (prod.status == "ALERT").any() else "PASS",
                  "production_alerts": prod[prod.status == "ALERT"].batch.tolist(),
                  "stress_tests_detected": report[(report.batch_type == "stress test") & (report.status == "ALERT")].batch.tolist(),
                  "thresholds": {"mae_ratio": MAE_RATIO_ALERT, "psi": psi_th}}
        (HERE / "monitoring_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        render_dashboard(report, HERE / "monitoring_dashboard.html", psi_th)

        mlflow.set_tracking_uri(C.MLFLOW_URI)
        mlflow.set_experiment("traffic_model_monitoring")
        with mlflow.start_run(run_name=f"monitoring_{datetime.now():%Y%m%d_%H%M}"):
            mlflow.log_params({"model": champ, "mae_ratio_threshold": MAE_RATIO_ALERT,
                               **{f"threshold_{k}": v for k, v in psi_th.items()}})
            for r in prod.itertuples():
                step = int(r.batch[-2:])
                mlflow.log_metrics({"batch_mae": r.mae, "psi_temp": r.psi_temp_c, "psi_weather": r.psi_weather,
                                    "psi_volume": r.psi_volume}, step=step)
            mlflow.log_metric("n_production_alerts", len(status["production_alerts"]))
            mlflow.log_artifact(str(HERE / "monitoring_dashboard.html"))
        logger.info("Overall production status: %s", status["overall_production_status"])
    except (OSError, ValueError, KeyError):
        logger.error("Monitoring failed", exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
