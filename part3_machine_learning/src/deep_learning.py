"""Part 3, Tasks 3 and 4: LSTM demand forecaster, explainability and model quantisation.

Problem      one-step-ahead forecast: predict next hour's traffic_volume from the previous 24 hours
             (volume, calendar, weather) plus the known calendar and weather for the target hour.
Model        PyTorch LSTM (1 layer, 64 units). Its last hidden state is joined with the
             target-hour covariates and passed to an MLP head.
Comparators  naive persistence (t-1), seasonal naive (same hour yesterday), the Task 1 champion
             (no lags), and a LightGBM trained on exactly the same inputs (lags flattened).
Explain      (1) the LSTM itself is explained with permutation importance (shuffle one input, measure the
             MAE increase). (2) SHAP TreeExplainer is applied to a comparable LightGBM trained on the same
             windows and features (allowed by the brief), and to the Task 1 champion to show demand drivers.
Advanced     dynamic int8 quantisation of the LSTM: size, latency and accuracy are compared with fp32.
             All runs are tracked in MLflow.

Usage:  python part3_machine_learning/src/deep_learning.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.pytorch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import torch  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

LOOKBACK = 24
VOL_SCALE = 7300.0
SEQ_FEATURES = ["vol_s", "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "is_weekend",
                "is_holiday", "temp_z", "sev_s", "is_precipitation"]
TARGET_COVARIATES = ["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "is_weekend", "is_holiday",
                     "month_sin", "month_cos", "temp_z", "sev_s", "is_precipitation", "is_low_visibility"]
EPOCHS, BATCH, LR, PATIENCE = 60, 256, 1e-3, 6

torch.manual_seed(C.RANDOM_STATE)
np.random.seed(C.RANDOM_STATE)


# ---------------------------------------------------------------------------
# Data windows
# ---------------------------------------------------------------------------
def build_windows(df: pd.DataFrame) -> dict:
    train_mask = df.date_time < C.VALID_START
    t_mu, t_sd = df.loc[train_mask, "temp_c"].mean(), df.loc[train_mask, "temp_c"].std()
    df = df.assign(vol_s=df.traffic_volume / VOL_SCALE, temp_z=(df.temp_c - t_mu) / t_sd, sev_s=df.weather_severity / 4)
    grid = df.set_index("date_time").reindex(pd.date_range(df.date_time.min(), df.date_time.max(), freq="h"))
    seq = grid[SEQ_FEATURES].to_numpy(np.float32)
    cov = grid[TARGET_COVARIATES].to_numpy(np.float32)
    y = grid["traffic_volume"].to_numpy(np.float32)
    present = ~np.isnan(seq).any(axis=1)
    # a window is valid only if all 24 history hours and the target hour exist (no gaps)
    run = np.convolve(present.astype(int), np.ones(LOOKBACK + 1, dtype=int), mode="valid") == LOOKBACK + 1
    targets = np.where(run)[0] + LOOKBACK
    X_seq = np.stack([seq[t - LOOKBACK:t] for t in targets])
    X_cov = cov[targets]
    Y = y[targets]
    ts = grid.index[targets]
    logger.info("Built %d complete 24h windows out of %d target hours (gaps excluded)", len(targets), int(present.sum()))
    split = np.where(ts < C.VALID_START, "train", np.where(ts < C.TEST_START, "valid", "test"))
    return {"X_seq": X_seq, "X_cov": X_cov, "y": Y, "ts": ts, "split": split, "temp_mu": t_mu, "temp_sd": t_sd,
            "lag1": X_seq[:, -1, 0] * VOL_SCALE, "lag24": X_seq[:, 0, 0] * VOL_SCALE}


def flat_features(w: dict) -> pd.DataFrame:
    """Same information as the LSTM, flattened for a tree model."""
    lags = pd.DataFrame(w["X_seq"][:, ::-1, 0] * VOL_SCALE, columns=[f"vol_lag_{i}" for i in range(1, LOOKBACK + 1)])
    cov = pd.DataFrame(w["X_cov"], columns=[f"target_{c}" for c in TARGET_COVARIATES])
    hist = pd.DataFrame({"hist_temp_mean_z": w["X_seq"][:, :, 7].mean(1), "hist_precip_hours": w["X_seq"][:, :, 9].sum(1)})
    return pd.concat([lags, cov, hist], axis=1)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class LSTMForecaster(nn.Module):
    def __init__(self, n_seq: int, n_cov: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_seq, hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_cov, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x_seq: torch.Tensor, x_cov: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x_seq)
        return self.head(torch.cat([h[-1], x_cov], dim=1)).squeeze(1)


def predict(model: nn.Module, X_seq: np.ndarray, X_cov: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X_seq), 2048):
            out.append(model(torch.from_numpy(X_seq[i:i + 2048]), torch.from_numpy(X_cov[i:i + 2048])).numpy())
    return np.concatenate(out) * VOL_SCALE


def train_lstm(w: dict) -> tuple[nn.Module, pd.DataFrame]:
    tr, va = w["split"] == "train", w["split"] == "valid"
    model = LSTMForecaster(len(SEQ_FEATURES), len(TARGET_COVARIATES))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    Xs, Xc, Y = (torch.from_numpy(w["X_seq"][tr]), torch.from_numpy(w["X_cov"][tr]),
                 torch.from_numpy(w["y"][tr] / VOL_SCALE))
    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(Y))
        total = 0.0
        for i in range(0, len(Y), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xs[idx], Xc[idx]), Y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val_mae = mean_absolute_error(w["y"][va], predict(model, w["X_seq"][va], w["X_cov"][va]))
        train_rmse = float(np.sqrt(total / len(Y)) * VOL_SCALE)
        history.append({"epoch": epoch, "train_rmse": train_rmse, "val_mae": val_mae})
        mlflow.log_metrics({"train_rmse": train_rmse, "val_mae": val_mae}, step=epoch)
        logger.info("Epoch %02d  train RMSE %.1f  validation MAE %.1f", epoch, train_rmse, val_mae)
        if val_mae < best - 1:
            best, wait = val_mae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                logger.info("Early stopping at epoch %d (best validation MAE %.1f)", epoch, best)
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def metrics(y, p) -> dict:
    return {"mae": float(mean_absolute_error(y, p)), "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}


def state_size_mb(model: nn.Module, path: Path) -> float:
    torch.save(model.state_dict(), path)
    return round(path.stat().st_size / 1e6, 3)


def latency_ms(model: nn.Module, X_seq: np.ndarray, X_cov: np.ndarray, reps: int = 20) -> float:
    xs, xc = torch.from_numpy(X_seq[:512]), torch.from_numpy(X_cov[:512])
    model.eval()
    with torch.no_grad():
        model(xs, xc)
        t0 = time.perf_counter()
        for _ in range(reps):
            model(xs, xc)
    return round((time.perf_counter() - t0) / reps * 1000, 2)


# ---------------------------------------------------------------------------
# Explainability
# ---------------------------------------------------------------------------
def shap_explanations(lgbm_lag: LGBMRegressor, X_lag_test: pd.DataFrame, champion, test_df: pd.DataFrame) -> dict:
    out = {}
    sample = X_lag_test.sample(2000, random_state=C.RANDOM_STATE)
    sv = shap.TreeExplainer(lgbm_lag).shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(0), index=sample.columns).sort_values(ascending=False)
    imp.round(2).to_csv(C.RESULTS_DIR / "shap_importance_lstm_comparator.csv", header=["mean_abs_shap"])
    out["lstm_comparator_top"] = imp.head(8).round(1).to_dict()
    plt.figure()
    shap.summary_plot(sv, sample, max_display=15, show=False, plot_size=(8, 5.5))
    plt.title("SHAP: LightGBM trained on the LSTM's inputs (next-hour forecast)", fontsize=10)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "shap_summary_lstm_comparator.png", dpi=150)
    plt.close("all")

    Xc = test_df[C.FEATURES].sample(2000, random_state=C.RANDOM_STATE)
    expl = shap.TreeExplainer(champion)
    sv2 = expl.shap_values(Xc)
    imp2 = pd.Series(np.abs(sv2).mean(0), index=Xc.columns).sort_values(ascending=False)
    imp2.round(2).to_csv(C.RESULTS_DIR / "shap_importance_demand_model.csv", header=["mean_abs_shap"])
    out["demand_model_top"] = imp2.head(8).round(1).to_dict()
    plt.figure()
    shap.summary_plot(sv2, Xc, max_display=15, show=False, plot_size=(8, 5.5))
    plt.title("SHAP: Task 1 champion (calendar + weather, no lags)", fontsize=10)
    plt.tight_layout()
    plt.savefig(C.FIG_DIR / "shap_summary_demand_model.png", dpi=150)
    plt.close("all")

    # local explanation: one weekday 08:00 hour in heavy weather vs clear
    row = test_df[(test_df.hour == 8) & (test_df.day_type == "Weekday") & (test_df.weather_main == "Snow")].head(1)
    if not row.empty:
        exp_row = expl(row[C.FEATURES])
        plt.figure()
        shap.plots.waterfall(exp_row[0], max_display=10, show=False)
        plt.title(f"Why the model predicts {champion.predict(row[C.FEATURES])[0]:,.0f} vehicles at "
                  f"{row.date_time.iloc[0]:%a %d %b %Y %H:00} (snow)", fontsize=9)
        plt.tight_layout()
        plt.savefig(C.FIG_DIR / "shap_waterfall_snowy_morning.png", dpi=150)
        plt.close("all")
        out["waterfall_example"] = {"datetime": str(row.date_time.iloc[0]), "actual": int(row.traffic_volume.iloc[0]),
                                    "predicted": float(champion.predict(row[C.FEATURES])[0])}
    logger.info("SHAP explanations saved (summary plots for both models and one local waterfall)")
    return out


def lstm_permutation_importance(model: nn.Module, X_seq: np.ndarray, X_cov: np.ndarray, y: np.ndarray,
                                base_mae: float, repeats: int = 3) -> pd.DataFrame:
    """Model-agnostic explanation of the LSTM itself (complements SHAP on the tree comparator).

    Each input is shuffled across test windows (for history inputs, the whole 24-hour sequence of that
    feature), which breaks its link with the target. The rise in MAE shows how much the LSTM relies on it.
    A separate random generator is used so the rest of the pipeline stays reproducible.
    """
    rng = np.random.default_rng(C.RANDOM_STATE)
    rows = []
    inputs = [("history", j, name) for j, name in enumerate(SEQ_FEATURES)] + \
             [("target hour", j, name) for j, name in enumerate(TARGET_COVARIATES)]
    for block, j, name in inputs:
        increases = []
        for _ in range(repeats):
            xs, xc = X_seq.copy(), X_cov.copy()
            perm = rng.permutation(len(y))
            if block == "history":
                xs[:, :, j] = xs[perm, :, j]
            else:
                xc[:, j] = xc[perm, j]
            increases.append(mean_absolute_error(y, predict(model, xs, xc)) - base_mae)
        rows.append({"input": f"{name} ({block})", "block": block, "mae_increase": float(np.mean(increases)),
                     "mae_increase_pct": float(100 * np.mean(increases) / base_mae)})
    imp = pd.DataFrame(rows).sort_values("mae_increase", ascending=False).round(2)
    imp.to_csv(C.RESULTS_DIR / "lstm_permutation_importance.csv", index=False)

    top = imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.barh(top["input"], top["mae_increase"], color=np.where(top["block"] == "history", "#2F5D8A", "#E07B39"))
    ax.set(xlabel="Increase in test MAE when the input is shuffled (vehicles/hour)",
           title=f"LSTM permutation importance (baseline MAE {base_mae:.0f})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#2F5D8A"), plt.Rectangle((0, 0), 1, 1, color="#E07B39")],
              labels=["previous 24 hours", "target-hour covariate"], frameon=False, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "lstm_permutation_importance.png", dpi=150)
    plt.close(fig)
    for r in imp.head(5).itertuples():
        logger.info("LSTM permutation importance: %-32s +%.0f MAE (+%.0f%%)", r.input, r.mae_increase, r.mae_increase_pct)
    return imp


def main() -> int:
    C.setup_logging(C.RESULTS_DIR / "logs" / "deep_learning.log")
    torch.set_num_threads(max(1, torch.get_num_threads()))
    try:
        df = C.load_features()
        w = build_windows(df)
        te = w["split"] == "test"
        tr_all = w["split"] != "test"
        y_te = w["y"][te]

        mlflow.set_tracking_uri(C.MLFLOW_URI)
        if mlflow.get_experiment_by_name("traffic_lstm_forecasting") is None:
            mlflow.create_experiment("traffic_lstm_forecasting",
                                     artifact_location=(C.MLFLOW_DIR / "artifacts" / "traffic_lstm_forecasting").resolve().as_uri())
        mlflow.set_experiment("traffic_lstm_forecasting")

        results = []
        # --- baselines
        results.append({"model": "naive_persistence_t-1", **metrics(y_te, w["lag1"][te])})
        results.append({"model": "seasonal_naive_t-24", **metrics(y_te, w["lag24"][te])})
        champion = joblib.load(C.MODELS_DIR / "regressor_champion.joblib")
        test_rows = df.set_index("date_time").loc[w["ts"][te]].reset_index()
        results.append({"model": "task1_champion_no_lags", **metrics(y_te, champion.predict(test_rows[C.FEATURES]))})

        # --- LSTM
        with mlflow.start_run(run_name="lstm_fp32"):
            mlflow.log_params({"lookback_hours": LOOKBACK, "hidden_units": 64, "layers": 1, "epochs_max": EPOCHS,
                               "batch_size": BATCH, "learning_rate": LR, "early_stopping_patience": PATIENCE,
                               "seq_features": ",".join(SEQ_FEATURES), "target_covariates": ",".join(TARGET_COVARIATES)})
            t0 = time.perf_counter()
            model, history = train_lstm(w)
            train_s = time.perf_counter() - t0
            p_lstm = predict(model, w["X_seq"][te], w["X_cov"][te])
            m = metrics(y_te, p_lstm)
            size = state_size_mb(model, C.MODELS_DIR / "lstm_forecaster_fp32.pt")
            lat = latency_ms(model, w["X_seq"][te], w["X_cov"][te])
            mlflow.log_metrics({**{f"test_{k}": v for k, v in m.items()}, "train_seconds": train_s,
                                "model_size_mb": size, "latency_ms_per_512": lat})
            try:
                # pickle format: the model was trained by this script, so loading it is trusted
                mlflow.pytorch.log_model(model, name="model", registered_model_name="traffic_lstm_forecaster",
                                         serialization_format="pickle")
            except (mlflow.exceptions.MlflowException, RuntimeError, TypeError) as exc:
                logger.warning("MLflow PyTorch export failed (%s); logging the state_dict as an artifact instead", exc)
                mlflow.log_artifact(str(C.MODELS_DIR / "lstm_forecaster_fp32.pt"))
            results.append({"model": "lstm_fp32", **m, "train_seconds": round(train_s, 1), "model_size_mb": size,
                            "latency_ms_per_512": lat})
            logger.info("LSTM fp32 test MAE %.1f RMSE %.1f R2 %.4f (%.0fs training)", m["mae"], m["rmse"], m["r2"], train_s)
            perm_imp = lstm_permutation_importance(model, w["X_seq"][te], w["X_cov"][te], y_te, m["mae"])
            mlflow.log_artifact(str(C.FIG_DIR / "lstm_permutation_importance.png"))
            mlflow.log_artifact(str(C.RESULTS_DIR / "lstm_permutation_importance.csv"))

        # --- Advanced technique: dynamic int8 quantisation
        with mlflow.start_run(run_name="lstm_int8_dynamic_quantised"):
            from torch.ao.quantization import quantize_dynamic
            qmodel = quantize_dynamic(model, {nn.LSTM, nn.Linear}, dtype=torch.qint8)
            p_q = predict(qmodel, w["X_seq"][te], w["X_cov"][te])
            mq = metrics(y_te, p_q)
            size_q = state_size_mb(qmodel, C.MODELS_DIR / "lstm_forecaster_int8.pt")
            lat_q = latency_ms(qmodel, w["X_seq"][te], w["X_cov"][te])
            mlflow.log_params({"technique": "torch dynamic quantisation", "dtype": "qint8", "layers": "LSTM,Linear"})
            mlflow.log_metrics({**{f"test_{k}": v for k, v in mq.items()}, "model_size_mb": size_q,
                                "latency_ms_per_512": lat_q, "size_reduction_pct": 100 * (1 - size_q / size),
                                "mae_change_pct": 100 * (mq["mae"] / m["mae"] - 1)})
            results.append({"model": "lstm_int8_quantised", **mq, "model_size_mb": size_q, "latency_ms_per_512": lat_q})
            logger.info("Quantised LSTM: size %.3f -> %.3f MB, latency %.1f -> %.1f ms, MAE %.1f -> %.1f",
                        size, size_q, lat, lat_q, m["mae"], mq["mae"])

        # --- comparable tree model on the same inputs (for SHAP)
        with mlflow.start_run(run_name="lgbm_lag_comparator"):
            X_flat = flat_features(w)
            lgbm = LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=C.RANDOM_STATE, verbose=-1)
            lgbm.fit(X_flat[tr_all], w["y"][tr_all])
            p_lgbm = lgbm.predict(X_flat[te])
            ml = metrics(y_te, p_lgbm)
            mlflow.log_params({"algorithm": "LightGBM", "inputs": "24 volume lags + target-hour covariates"})
            mlflow.log_metrics({f"test_{k}": v for k, v in ml.items()})
            joblib.dump(lgbm, C.MODELS_DIR / "lgbm_lag_comparator.joblib", compress=3)
            results.append({"model": "lightgbm_same_inputs", **ml})
            logger.info("LightGBM comparator test MAE %.1f R2 %.4f", ml["mae"], ml["r2"])

        res = pd.DataFrame(results).round(4)
        res.to_csv(C.RESULTS_DIR / "deep_learning_metrics.csv", index=False)
        history.to_csv(C.RESULTS_DIR / "lstm_training_history.csv", index=False)
        joblib.dump({"temp_mu": w["temp_mu"], "temp_sd": w["temp_sd"], "vol_scale": VOL_SCALE, "lookback": LOOKBACK,
                     "seq_features": SEQ_FEATURES, "target_covariates": TARGET_COVARIATES},
                    C.MODELS_DIR / "lstm_preprocessing.joblib")

        # --- figures
        fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 2.4]})
        axes[0].plot(history.epoch, history.train_rmse, label="train RMSE")
        axes[0].plot(history.epoch, history.val_mae, label="validation MAE")
        axes[0].set(title="LSTM training curve", xlabel="Epoch", ylabel="Vehicles / hour")
        axes[0].legend(frameon=False)
        wk = (w["ts"][te] >= "2018-05-07") & (w["ts"][te] < "2018-05-14")
        axes[1].plot(w["ts"][te][wk], y_te[wk], color="black", lw=1.8, label="Actual")
        axes[1].plot(w["ts"][te][wk], p_lstm[wk], color="#C0392B", lw=1.2, label=f"LSTM (MAE {m['mae']:.0f})")
        axes[1].plot(w["ts"][te][wk], w["lag24"][te][wk], color="grey", ls=":", lw=1, label="Same hour yesterday")
        axes[1].set(title="Next-hour forecasts, hold-out week 7-13 May 2018")
        axes[1].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(C.FIG_DIR / "lstm_training_and_forecast.png", dpi=150)
        plt.close(fig)

        shap_info = shap_explanations(lgbm, X_flat[te], champion, df[df.date_time >= C.TEST_START])
        (C.RESULTS_DIR / "deep_learning_summary.json").write_text(json.dumps(
            {"windows": {s: int((w["split"] == s).sum()) for s in ("train", "valid", "test")}, "shap": shap_info,
             "lstm_permutation_importance_top": perm_imp.head(6).set_index("input")["mae_increase"].to_dict(),
             "metrics": res.to_dict(orient="records")}, indent=2, default=str), encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError):
        logger.error("Deep learning stage failed", exc_info=True)
        return 1
    logger.info("Deep learning, explainability and quantisation complete")
    return 0


if __name__ == "__main__":
    sys.exit(main())
