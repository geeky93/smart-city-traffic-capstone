"""Integration tests for the CLI (Part 2) and the model input builder (Part 3).

These tests read the processed data in part2_python/output/, so run the pipeline first
(python part2_python/pipeline.py). They are skipped automatically if that file is missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
FEATURES = REPO / "part2_python" / "output" / "traffic_features.csv"
sys.path.insert(0, str(REPO / "part2_python" / "cli_app"))
sys.path.insert(0, str(REPO / "part3_machine_learning" / "src"))

pytestmark = pytest.mark.skipif(not FEATURES.exists(), reason="run part2_python/pipeline.py first")

import traffic_cli as cli  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_cli_log(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "LOG_PATH", tmp_path / "cli_test.log")
    yield


def test_cli_lookup_valid(capsys):
    assert cli.main(["lookup", "--datetime", "2017-05-10 08:00"]) == 0
    assert "5,847 vehicles/hour" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["lookup", "--datetime", "2017-13-45 08:00"],
    ["best-time", "--weather", "Tornado"],
    ["peaks", "--top", "50"],
    ["compare", "--hour", "30"],
    ["day", "--date", "2015-02-30"],
])
def test_cli_invalid_input_exits_2_without_traceback(argv, capsys):
    assert cli.main(argv) == 2
    err = capsys.readouterr().err
    assert "ERROR" in err and "Traceback" not in err


def test_cli_logs_command_invocation(tmp_path):
    cli.main(["summary", "--year", "2017"])
    log = (tmp_path / "cli_test.log").read_text(encoding="utf-8")
    assert "INFO" in log and "Command invoked: summary" in log


def test_cli_interactive_mode(monkeypatch, capsys):
    answers = iter(["6", "2017", "q"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    assert cli.main(["interactive"]) == 0
    assert "Summary (2017)" in capsys.readouterr().out


def test_model_inputs_match_training_feature_set():
    import common as C
    X = C.features_from_inputs(pd.DatetimeIndex(["2018-10-15 08:00"]), "Snow", -5.0, snow_1h=0.5)
    assert list(X[C.FEATURES].columns) == C.FEATURES
    assert X.loc[0, "is_rush_hour"] == 1 and X.loc[0, "wx_Snow"] == 1 and X.loc[0, "weather_severity"] == 4


def test_model_inputs_reject_unknown_weather():
    import common as C
    with pytest.raises(ValueError):
        C.features_from_inputs(pd.DatetimeIndex(["2018-10-15 08:00"]), "Tornado", 10.0)
