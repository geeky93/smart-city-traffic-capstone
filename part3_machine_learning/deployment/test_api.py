"""Smoke test of the FastAPI mock-up, run in-process with FastAPI's TestClient (no server needed).

Usage:  python part3_machine_learning/deployment/test_api.py
Saves every request and response to deployment/sample_api_responses.json.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "src"))
import common as C  # noqa: E402

logger = logging.getLogger(__name__)

CASES = [
    ("GET", "/health", None, 200),
    ("POST", "/predict/volume", {"date_time": "2018-10-15T08:00:00", "weather_main": "Clear", "temp_c": 9}, 200),
    ("POST", "/predict/volume", {"date_time": "2018-10-15T08:00:00", "weather_main": "Snow", "temp_c": -5,
                                 "snow_1h": 0.5, "clouds_all": 90}, 200),
    ("POST", "/predict/volume", {"date_time": "2018-10-14T03:00:00", "weather_main": "Clouds", "temp_c": 5}, 200),
    ("POST", "/predict/risk", {"date_time": "2018-10-16T17:00:00", "weather_main": "Fog", "temp_c": 6}, 200),
    ("POST", "/predict/risk", {"date_time": "2018-10-16T03:00:00", "weather_main": "Clear", "temp_c": 6}, 200),
    ("POST", "/recommend", {"day_type": "weekday", "earliest": 9, "latest": 15}, 200),
    ("POST", "/recommend", {"date": "2018-12-24", "weather": "Snow", "temp_c": -8, "earliest": 6, "latest": 20,
                            "duration": 2}, 200),
    ("POST", "/predict/volume", {"date_time": "not-a-date", "weather_main": "Clear"}, 422),
    ("POST", "/predict/volume", {"date_time": "2018-10-15T08:00:00", "weather_main": "Tornado"}, 422),
    ("POST", "/recommend", {"earliest": 18, "latest": 7}, 422),
]


def main() -> int:
    C.setup_logging(C.RESULTS_DIR / "logs" / "api_test.log")
    from fastapi.testclient import TestClient
    from deployment.app import app

    client = TestClient(app)
    records, failures = [], 0
    for method, path, body, expected in CASES:
        resp = client.get(path) if method == "GET" else client.post(path, json=body)
        ok = resp.status_code == expected
        failures += not ok
        (logger.info if ok else logger.error)("%s %s -> %d (expected %d)", method, path, resp.status_code, expected)
        records.append({"request": {"method": method, "path": path, "body": body},
                        "status": resp.status_code, "expected_status": expected, "response": resp.json()})
    (HERE / "sample_api_responses.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    if failures:
        logger.error("%d API test case(s) failed", failures)
        return 1
    logger.info("All %d API test cases passed", len(CASES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
