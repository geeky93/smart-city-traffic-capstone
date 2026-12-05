"""Part 3, Task 1 (and Tasks 4/6.1/6.2): supervised models with MLflow tracking.

Regression     predict hourly traffic_volume
               v1 Ridge (linear baseline), v2 Random Forest, v3 LightGBM (tuned)
Classification predict the proxy accident-risk label high_risk
               v1 Logistic Regression (baseline), v2 Random Forest, v3 LightGBM

Every run logs its parameters, metrics, training time and model to MLflow
(sqlite backend in part3_machine_learning/mlflow/). Every model is registered
as a new version of its registered model, and the best one gets the alias
"champion". Compressed joblib copies go to models/ for the API and the recommender.

Usage:  python part3_machine_learning/src/train_supervised.py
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
import mlflow.lightgbm  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier, LGBMRegressor  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)

REG_MODEL_NAME = "traffic_volume_regressor"
CLF_MODEL_NAME = "accident_risk_classifier"


def mlflow_experiment(name: str) -> None:
    mlflow.set_tracking_uri(C.MLFLOW_URI)
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(C.MLFLOW_DIR / "artifacts" / name).resolve().as_uri())
    mlflow.set_experiment(name)


def log_and_register(model, X_example: pd.DataFrame, registered_name: str) -> None:
    """Log the model in its native MLflow flavour and register a new version."""
    if isinstance(model, (LGBMRegressor, LGBMClassifier)):
        mlflow.lightgbm.log_model(model, name="model", registered_model_name=registered_name, input_example=X_example)
    else:
        # MLflow 3 serialises sklearn with skops. Tree node storage must be trusted explicitly;
        # it is safe here because these models were trained by this script.
        mlflow.sklearn.log_model(model, name="model", registered_model_name=registered_name,
                                 input_example=X_example, skops_trusted_types=["sklearn.tree._tree.Tree"])


def model_size_mb(model, path: Path) -> float:
    joblib.dump(model, path, compress=3)
    return round(path.stat().st_size / 1e6, 2)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------
def regression_metrics(y, pred) -> dict:
    return {"mae": float(mean_absolute_error(y, pred)), "rmse": float(np.sqrt(mean_squared_error(y, pred))),
            "r2": float(r2_score(y, pred)),
            "mape_daytime_pct": float(np.mean(np.abs((y - pred) / y)[y >= 1000]) * 100)}


def tune_lgbm_regressor(train: pd.DataFrame) -> dict:
    """Small time-aware search: fit on data before Oct 2017 and validate on Oct-Dec 2017."""
    fit = train[train.date_time < C.VALID_START]
    val = train[train.date_time >= C.VALID_START]
    grid = [
        {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20},
        {"n_estimators": 800, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 20},
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 127, "min_child_samples": 40},
    ]
    best, best_mae = None, np.inf
    with mlflow.start_run(run_name="lgbm_tuning") as parent:
        mlflow.set_tag("stage", "hyperparameter_search")
        for i, params in enumerate(grid, 1):
            with mlflow.start_run(run_name=f"lgbm_cfg{i}", nested=True):
                m = LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=C.RANDOM_STATE, verbose=-1, **params)
                m.fit(fit[C.FEATURES], fit[C.REG_TARGET])
                mae = mean_absolute_error(val[C.REG_TARGET], m.predict(val[C.FEATURES]))
                mlflow.log_params(params)
                mlflow.log_metric("val_mae", mae)
                logger.info("Tuning config %d %s -> validation MAE %.1f", i, params, mae)
                if mae < best_mae:
                    best, best_mae = params, mae
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_val_mae", best_mae)
    logger.info("Selected LightGBM config %s (validation MAE %.1f)", best, best_mae)
    return best


def train_regression(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mlflow_experiment("traffic_volume_regression")
    best_lgbm = tune_lgbm_regressor(train)
    candidates = [
        ("v1_ridge_baseline", make_pipeline(StandardScaler(), Ridge(alpha=1.0)), {"algorithm": "Ridge", "alpha": 1.0}),
        ("v2_random_forest", RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5, n_jobs=-1,
                                                   random_state=C.RANDOM_STATE),
         {"algorithm": "RandomForest", "n_estimators": 100, "max_depth": 14, "min_samples_leaf": 5}),
        ("v3_lightgbm", LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                      random_state=C.RANDOM_STATE, verbose=-1, **best_lgbm),
         {"algorithm": "LightGBM", **best_lgbm}),
    ]
    rows, fitted = [], {}
    X_tr, y_tr, X_te, y_te = train[C.FEATURES], train[C.REG_TARGET], test[C.FEATURES], test[C.REG_TARGET]
    for name, model, params in candidates:
        with mlflow.start_run(run_name=name):
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_s = time.perf_counter() - t0
            pred = model.predict(X_te)
            m = regression_metrics(y_te, pred)
            m["train_seconds"] = round(train_s, 2)
            m["model_size_mb"] = model_size_mb(model, C.MODELS_DIR / f"regressor_{name}.joblib")
            mlflow.log_params({**params, "n_features": len(C.FEATURES), "train_rows": len(X_tr),
                               "test_period": "2018-01-01..2018-09-30"})
            mlflow.log_metrics(m)
            mlflow.set_tags({"task": "regression", "target": C.REG_TARGET, "model_version_label": name.split("_")[0]})
            log_and_register(model, X_te.head(3), REG_MODEL_NAME)
            logger.info("Regression %-18s MAE=%.1f RMSE=%.1f R2=%.4f (%.1fs, %.1f MB)", name, m["mae"], m["rmse"],
                        m["r2"], train_s, m["model_size_mb"])
            rows.append({"model": name, **m, "run_id": mlflow.active_run().info.run_id})
            fitted[name] = (model, pred)
    results = pd.DataFrame(rows)
    return results, fitted


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def classification_metrics(y, prob, threshold: float = 0.5) -> dict:
    pred = (prob >= threshold).astype(int)
    return {"accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "roc_auc": float(roc_auc_score(y, prob)), "pr_auc": float(average_precision_score(y, prob))}


def train_classification(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    mlflow_experiment("accident_risk_classification")
    pos_rate = train[C.CLF_TARGET].mean()
    spw = (1 - pos_rate) / pos_rate
    logger.info("Training positive rate %.3f; scale_pos_weight=%.2f", pos_rate, spw)
    candidates = [
        ("v1_logistic_baseline", make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")),
         {"algorithm": "LogisticRegression", "class_weight": "balanced", "C": 1.0}),
        ("v2_random_forest", RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=3,
                                                    class_weight="balanced_subsample", n_jobs=-1,
                                                    random_state=C.RANDOM_STATE),
         {"algorithm": "RandomForest", "n_estimators": 200, "max_depth": 14, "class_weight": "balanced_subsample"}),
        ("v3_lightgbm", LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=spw,
                                       random_state=C.RANDOM_STATE, verbose=-1),
         {"algorithm": "LightGBM", "n_estimators": 500, "learning_rate": 0.05, "num_leaves": 63,
          "scale_pos_weight": round(spw, 2)}),
    ]
    rows, fitted = [], {}
    X_tr, y_tr, X_te, y_te = train[C.FEATURES], train[C.CLF_TARGET], test[C.FEATURES], test[C.CLF_TARGET]
    for name, model, params in candidates:
        with mlflow.start_run(run_name=name):
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_s = time.perf_counter() - t0
            prob = model.predict_proba(X_te)[:, 1]
            m = classification_metrics(y_te, prob)
            m["train_seconds"] = round(train_s, 2)
            m["model_size_mb"] = model_size_mb(model, C.MODELS_DIR / f"classifier_{name}.joblib")
            mlflow.log_params({**params, "n_features": len(C.FEATURES), "threshold": 0.5,
                               "label": "proxy high_risk (High/Severe congestion AND severe or low-visibility weather)"})
            mlflow.log_metrics(m)
            mlflow.set_tags({"task": "classification", "target": C.CLF_TARGET, "label_type": "proxy",
                             "model_version_label": name.split("_")[0]})
            log_and_register(model, X_te.head(3), CLF_MODEL_NAME)
            logger.info("Classifier %-22s Acc=%.3f P=%.3f R=%.3f F1=%.3f AUC=%.3f", name, m["accuracy"],
                        m["precision"], m["recall"], m["f1"], m["roc_auc"])
            rows.append({"model": name, **m, "run_id": mlflow.active_run().info.run_id})
            fitted[name] = (model, prob)
    return pd.DataFrame(rows), fitted


# ---------------------------------------------------------------------------
# Registry, champion selection and reporting
# ---------------------------------------------------------------------------
def set_champion(model_name: str, results: pd.DataFrame, metric: str, higher_is_better: bool) -> str:
    client = mlflow.MlflowClient(C.MLFLOW_URI)
    best = results.sort_values(metric, ascending=not higher_is_better).iloc[0]
    versions = client.search_model_versions(f"name='{model_name}'")
    by_run = {v.run_id: v.version for v in versions}
    version = by_run[best["run_id"]]
    client.set_registered_model_alias(model_name, "champion", version)
    client.set_model_version_tag(model_name, version, "selected_by", f"best {metric} on 2018 hold-out")
    logger.info("Registry: %s version %s (%s) set as @champion by %s", model_name, version, best["model"], metric)
    return best["model"]


def error_breakdown(test: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """MAE by condition, used by the bias/fairness report."""
    d = test.assign(abs_err=np.abs(test[C.REG_TARGET] - pred), pred=pred)
    d["hour_band"] = pd.cut(d["hour"], [-1, 5, 9, 14, 18, 23], labels=["00-05", "06-09", "10-14", "15-18", "19-23"]).astype(str)
    d["season"] = d["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
                                  6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
    out = []
    for dim in ["weather_main", "day_type", "hour_band", "season"]:
        g = d.groupby(dim).agg(n=("abs_err", "size"), mae=("abs_err", "mean"), mean_volume=(C.REG_TARGET, "mean"),
                               bias=("pred", "mean"))
        g["bias"] = g["bias"] - g["mean_volume"]
        g["mae_pct_of_mean"] = 100 * g["mae"] / g["mean_volume"]
        out.append(g.reset_index().rename(columns={dim: "group"}).assign(dimension=dim))
    return pd.concat(out)[["dimension", "group", "n", "mean_volume", "mae", "mae_pct_of_mean", "bias"]].round(1)


def plot_results(test: pd.DataFrame, reg_fit: dict, clf_fit: dict, reg_best: str) -> None:
    week = (test.date_time >= "2018-05-07") & (test.date_time < "2018-05-14")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(test.loc[week, "date_time"], test.loc[week, C.REG_TARGET], color="black", lw=1.8, label="Actual")
    for name, col in [("v1_ridge_baseline", "#E07B39"), (reg_best, "#2F5D8A")]:
        ax.plot(test.loc[week, "date_time"], reg_fit[name][1][week.values], lw=1.3, color=col, label=name)
    ax.set(title="Hold-out week (7-13 May 2018): actual vs predicted hourly volume", ylabel="Vehicles / hour")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "reg_actual_vs_predicted_week.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, (model, prob) in clf_fit.items():
        fpr, tpr, _ = roc_curve(test[C.CLF_TARGET], prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(test[C.CLF_TARGET], prob):.3f})")
    axes[0].plot([0, 1], [0, 1], ls=":", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: proxy accident-risk classifiers")
    axes[0].legend(frameon=False, fontsize=7)
    best_clf = max(clf_fit, key=lambda k: f1_score(test[C.CLF_TARGET], (clf_fit[k][1] >= 0.5).astype(int)))
    cm = confusion_matrix(test[C.CLF_TARGET], (clf_fit[best_clf][1] >= 0.5).astype(int))
    axes[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        axes[1].text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"],
                title=f"Confusion matrix: {best_clf}")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "clf_roc_confusion.png", dpi=150)
    plt.close(fig)
    logger.info("Saved figures reg_actual_vs_predicted_week.png and clf_roc_confusion.png to %s", C.FIG_DIR)


def main() -> int:
    C.setup_logging(C.RESULTS_DIR / "logs" / "train_supervised.log")
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        df = C.load_features()
        train, test = C.time_split(df)
        reg_res, reg_fit = train_regression(train, test)
        clf_res, clf_fit = train_classification(train, test)

        reg_best = set_champion(REG_MODEL_NAME, reg_res, "mae", higher_is_better=False)
        clf_best = set_champion(CLF_MODEL_NAME, clf_res, "f1", higher_is_better=True)
        joblib.dump(reg_fit[reg_best][0], C.MODELS_DIR / "regressor_champion.joblib", compress=3)
        joblib.dump(clf_fit[clf_best][0], C.MODELS_DIR / "classifier_champion.joblib", compress=3)

        reg_res.round(4).to_csv(C.RESULTS_DIR / "regression_metrics.csv", index=False)
        clf_res.round(4).to_csv(C.RESULTS_DIR / "classification_metrics.csv", index=False)
        error_breakdown(test, reg_fit[reg_best][1]).to_csv(C.RESULTS_DIR / "regression_error_breakdown.csv", index=False)
        clf_by_weather = test.assign(pred=(clf_fit[clf_best][1] >= 0.5).astype(int)).groupby("weather_main").apply(
            lambda g: pd.Series({"n": len(g), "positives": int(g[C.CLF_TARGET].sum()),
                                 "recall": recall_score(g[C.CLF_TARGET], g.pred, zero_division=np.nan),
                                 "false_positive_rate": float(((g.pred == 1) & (g[C.CLF_TARGET] == 0)).sum()
                                                              / max((g[C.CLF_TARGET] == 0).sum(), 1))}),
            include_groups=False)
        clf_by_weather.round(3).to_csv(C.RESULTS_DIR / "classification_by_weather.csv")
        registry = {
            "feature_list": C.FEATURES,
            "split": {"train": "2012-10-02..2017-12-31", "test": "2018-01-01..2018-09-30"},
            "congestion_thresholds": C.congestion_thresholds(df),
            "regression": {"registered_model": REG_MODEL_NAME, "champion": reg_best,
                           "versions": reg_res.round(4).to_dict(orient="records")},
            "classification": {"registered_model": CLF_MODEL_NAME, "champion": clf_best,
                               "versions": clf_res.round(4).to_dict(orient="records")},
        }
        (C.MODELS_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
        plot_results(test, reg_fit, clf_fit, reg_best)
    except (OSError, ValueError, KeyError, mlflow.exceptions.MlflowException):
        logger.error("Supervised training failed", exc_info=True)
        return 1
    logger.info("Supervised training complete. Champions: regression=%s, classification=%s", reg_best, clf_best)
    return 0


if __name__ == "__main__":
    sys.exit(main())
