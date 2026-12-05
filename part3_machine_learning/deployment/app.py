"""Part 3, Task 6.3: FastAPI deployment mock-up.

Serves the champion models and the recommender over HTTP.

Endpoints
    GET  /health              service status, model versions and the metrics they were selected on
    POST /predict/volume      hourly traffic volume and congestion category for given time and weather
    POST /predict/risk        probability for the proxy accident-risk label (NOT a real accident prediction)
    POST /recommend           best and worst travel windows, with a plain-language message

Run
    cd part3_machine_learning
    uvicorn deployment.app:app --reload --port 8000
    open http://127.0.0.1:8000/docs   (interactive Swagger UI)

Every request is logged (INFO). Invalid inputs are rejected by Pydantic with HTTP 422.
Predictions are also appended to monitoring/prediction_log.csv so that monitor.py can check
them for drift.
"""
from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3 / "src"))
sys.path.insert(0, str(PART3 / "recommendation_system"))
import common as C  # noqa: E402
from recommender import TravelTimeRecommender  # noqa: E402

logger = logging.getLogger(__name__)

WeatherMain = Literal["Clear", "Clouds", "Rain", "Drizzle", "Snow", "Mist", "Fog", "Haze", "Thunderstorm", "Smoke", "Squall"]
PREDICTION_LOG = PART3 / "monitoring" / "prediction_log.csv"
MODEL_VERSION = "traffic_volume_regressor@champion"


class TrafficInput(BaseModel):
    date_time: datetime = Field(..., examples=["2018-10-15T08:00:00"], description="Hour to predict (local time)")
    weather_main: WeatherMain = Field("Clear", description="Forecast weather category")
    temp_c: float = Field(10.0, ge=-45, le=45, description="Forecast temperature in Celsius")
    rain_1h: float = Field(0.0, ge=0, le=300, description="Forecast rain in mm for the hour")
    snow_1h: float = Field(0.0, ge=0, le=100)
    clouds_all: int = Field(50, ge=0, le=100)
    is_holiday: bool = False


class VolumeOutput(BaseModel):
    date_time: datetime
    predicted_volume: int
    congestion_category: str
    model_version: str


class RiskOutput(BaseModel):
    date_time: datetime
    high_risk_probability: float
    high_risk: bool
    note: str = "Proxy label (High/Severe congestion with severe or low-visibility weather); not an accident prediction."


class RecommendInput(BaseModel):
    day_type: Literal["weekday", "weekend", "holiday"] = "weekday"
    date: str | None = Field(None, examples=["2018-10-15"], description="Optional date; overrides day_type")
    weather: WeatherMain = "Clear"
    temp_c: float | None = Field(None, ge=-45, le=45)
    earliest: int = Field(6, ge=0, le=23)
    latest: int = Field(20, ge=0, le=23)
    duration: int = Field(1, ge=1, le=12)


def _load_registry() -> dict:
    return json.loads((C.MODELS_DIR / "model_registry.json").read_text(encoding="utf-8"))


app = FastAPI(title="Smart City Traffic Intelligence API", version="1.0.0",
              description="Deployment mock-up for the I-94 traffic models (NUS AMLDS capstone).")
REGRESSOR = joblib.load(C.MODELS_DIR / "regressor_champion.joblib")
CLASSIFIER = joblib.load(C.MODELS_DIR / "classifier_champion.joblib")
REGISTRY = _load_registry()
THRESHOLDS = REGISTRY["congestion_thresholds"]
RECOMMENDER = TravelTimeRecommender()


def _features(inp: TrafficInput) -> pd.DataFrame:
    return C.features_from_inputs(pd.DatetimeIndex([inp.date_time]), inp.weather_main, inp.temp_c, inp.rain_1h,
                                  inp.snow_1h, inp.clouds_all, int(inp.is_holiday))


def _log_prediction(inp: TrafficInput, volume: float) -> None:
    PREDICTION_LOG.parent.mkdir(exist_ok=True)
    new = not PREDICTION_LOG.exists()
    with PREDICTION_LOG.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["logged_at", "date_time", "weather_main", "temp_c", "predicted_volume", "model_version"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), inp.date_time.isoformat(), inp.weather_main,
                    inp.temp_c, round(volume), MODEL_VERSION])


@app.get("/health")
def health() -> dict:
    reg, clf = REGISTRY["regression"], REGISTRY["classification"]
    pick = lambda block: next(v for v in block["versions"] if v["model"] == block["champion"])  # noqa: E731
    return {"status": "ok",
            "regressor": {"name": reg["registered_model"], "champion": reg["champion"], "test_mae": pick(reg)["mae"],
                          "test_r2": pick(reg)["r2"]},
            "classifier": {"name": clf["registered_model"], "champion": clf["champion"], "test_f1": pick(clf)["f1"],
                           "test_roc_auc": pick(clf)["roc_auc"]}}


@app.post("/predict/volume", response_model=VolumeOutput)
def predict_volume(inp: TrafficInput) -> VolumeOutput:
    logger.info("POST /predict/volume %s", inp.model_dump(mode="json"))
    vol = max(0.0, float(REGRESSOR.predict(_features(inp)[C.FEATURES])[0]))
    _log_prediction(inp, vol)
    return VolumeOutput(date_time=inp.date_time, predicted_volume=round(vol),
                        congestion_category=C.categorise(vol, THRESHOLDS), model_version=MODEL_VERSION)


@app.post("/predict/risk", response_model=RiskOutput)
def predict_risk(inp: TrafficInput) -> RiskOutput:
    logger.info("POST /predict/risk %s", inp.model_dump(mode="json"))
    p = float(CLASSIFIER.predict_proba(_features(inp)[C.FEATURES])[0, 1])
    return RiskOutput(date_time=inp.date_time, high_risk_probability=round(p, 4), high_risk=p >= 0.5)


@app.post("/recommend")
def recommend(inp: RecommendInput) -> dict:
    logger.info("POST /recommend %s", inp.model_dump())
    try:
        rec = RECOMMENDER.recommend(inp.day_type, inp.date, inp.weather, inp.temp_c, inp.earliest, inp.latest,
                                    inp.duration)
    except ValueError as exc:
        logger.error("Invalid recommendation request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"best_window": rec.best_window, "expected_volume": rec.best_expected_volume,
            "category": rec.best_category, "avoid_window": rec.worst_window, "reduction_pct": rec.reduction_pct,
            "message": rec.message}
