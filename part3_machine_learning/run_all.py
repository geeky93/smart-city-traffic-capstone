"""Run every Part 3 stage in order, so the results can be reproduced with one command.

    python part3_machine_learning/run_all.py            # keep the existing MLflow history
    python part3_machine_learning/run_all.py --fresh    # start from an empty MLflow store

Requires part2_python/pipeline.py to have been run first (it creates traffic_features.csv).
Each stage runs as its own process and writes its own log under results/logs/.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

STAGES = [
    ("Task 1/4/6: supervised models + MLflow", ["src/train_supervised.py"]),
    ("Task 2: clustering + association rules", ["src/unsupervised.py"]),
    ("Task 3/4: LSTM + SHAP + quantisation", ["src/deep_learning.py"]),
    ("Task 5: recommendation system", ["recommendation_system/recommender.py", "--build-table"]),
    ("Task 6.3: API smoke tests", ["deployment/test_api.py"]),
    ("Task 6.4/6.5: monitoring + alerting", ["monitoring/monitor.py"]),
    ("Task 6.2: export MLflow summary", ["src/export_mlflow_summary.py"]),
]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(module)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true", help="delete mlflow.db and MLflow artifacts first")
    args = p.parse_args()
    if args.fresh:
        for target in (HERE / "mlflow" / "mlflow.db", HERE / "mlflow" / "artifacts"):
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
        (HERE / "monitoring" / "prediction_log.csv").unlink(missing_ok=True)
        logger.warning("Fresh run: removed the previous MLflow store and the prediction log")
    for title, cmd in STAGES:
        t0 = time.perf_counter()
        logger.info("Starting %s", title)
        result = subprocess.run([sys.executable, *cmd], cwd=HERE, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error("Stage failed: %s\n%s", title, result.stderr[-3000:])
            return result.returncode
        logger.info("Finished %s in %.0fs", title, time.perf_counter() - t0)
    logger.info("All Part 3 stages completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
