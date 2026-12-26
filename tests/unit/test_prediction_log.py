from __future__ import annotations

import csv
import json
import os
import stat
from datetime import UTC, datetime, timedelta

import pytest

from src.monitoring.drift import MonitoringContract
from src.monitoring.prediction_log import PredictionLog, PredictionLogError, export_window, main

NOW = datetime(2026, 12, 26, 12, tzinfo=UTC)
CONTRACT = {
    "contract_schema_version": "1.0",
    "model": {
        "model_name": "fraud",
        "model_version": "3",
        "run_id": "run-3",
        "deployment_id": None,
        "threshold": 0.4,
        "threshold_source": "model_metadata",
    },
    "feature_schema": {"numeric_cols": ["TransactionAmt", "C1"], "categorical_cols": ["ProductCD"]},
    "monitoring": {
        "probability_column": "fraud_probability",
        "decision_column": "fraud_prediction",
    },
}


def _append(log, *amounts, now=NOW, version="3", **extra):
    log.append(
        records=[{"TransactionAmt": amount, **extra} for amount in amounts],
        predictions=[
            {"fraud_probability": 0.5, "fraud_prediction": 1, "threshold": 0.4} for _ in amounts
        ],
        feature_names=frozenset({"TransactionAmt", "C1", "ProductCD"}),
        model_name="fraud",
        model_version=version,
        run_id=f"run-{version}",
        request_id="request-1",
        now=now,
    )


def _lines(directory):
    return [
        json.loads(line)
        for path in sorted(directory.glob("predictions-*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def _export(directory, output, start=NOW - timedelta(days=1), end=NOW + timedelta(days=1)):
    return export_window(directory, MonitoringContract.from_dict(CONTRACT), start, end, output)


def test_log_keeps_only_model_features_and_prediction_identity(tmp_path):
    log = PredictionLog(tmp_path / "log", retention_days=30)
    _append(log, 10.0, 20.0, ProductCD="W", C1=None, card_holder="must not be stored")

    first, second = _lines(tmp_path / "log")
    assert first["features"] == {"TransactionAmt": 10.0, "ProductCD": "W"}
    assert (first["record_index"], second["record_index"]) == (0, 1)
    assert first["request_id"] == "request-1"
    assert (first["model_version"], first["run_id"]) == ("3", "run-3")
    assert first["prediction"]["fraud_probability"] == 0.5
    assert "must not be stored" not in (tmp_path / "log/predictions-2026-12-26.jsonl").read_text()


def test_log_files_are_owner_only(tmp_path):
    _append(PredictionLog(tmp_path / "log", 30), 1.0)
    assert stat.S_IMODE((tmp_path / "log").stat().st_mode) == 0o700
    path = tmp_path / "log/predictions-2026-12-26.jsonl"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_retention_removes_only_expired_log_files(tmp_path):
    log = PredictionLog(tmp_path, retention_days=2)
    _append(log, 1.0, now=NOW - timedelta(days=2))
    _append(log, 2.0, now=NOW - timedelta(days=1))
    unrelated = tmp_path / "notes-2020-01-01.jsonl"
    unrelated.write_text("keep")

    _append(log, 3.0)

    assert [entry["features"]["TransactionAmt"] for entry in _lines(tmp_path)] == [2.0, 3.0]
    assert unrelated.read_text() == "keep"


def test_failed_write_leaves_no_partial_line(tmp_path, monkeypatch):
    log = PredictionLog(tmp_path, 30)
    _append(log, 1.0)
    real_write = os.write
    monkeypatch.setattr(os, "write", lambda fd, data: real_write(fd, data[:5]))
    with pytest.raises(OSError, match="short write"):
        _append(log, 2.0)
    monkeypatch.undo()
    _append(log, 3.0)

    assert [entry["features"]["TransactionAmt"] for entry in _lines(tmp_path)] == [1.0, 3.0]


@pytest.mark.parametrize("days", [0, -1])
def test_retention_must_be_positive(tmp_path, days):
    with pytest.raises(ValueError, match="at least one day"):
        PredictionLog(tmp_path, days)


def test_export_selects_window_and_model_with_all_contract_columns(tmp_path):
    log = PredictionLog(tmp_path / "log", 30)
    _append(log, 1.0, now=NOW - timedelta(days=3))
    _append(log, 2.0, 3.0)
    _append(log, 4.0, version="4")
    output = tmp_path / "current.csv"

    assert _export(tmp_path / "log", output) == 2

    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["TransactionAmt"] for row in rows] == ["2.0", "3.0"]
    assert set(rows[0]) == {
        "TransactionAmt",
        "C1",
        "ProductCD",
        "fraud_probability",
        "fraud_prediction",
    }
    assert rows[0]["C1"] == ""


def test_export_never_overwrites_and_reports_empty_windows(tmp_path):
    _append(PredictionLog(tmp_path / "log", 30), 1.0)
    output = tmp_path / "current.csv"
    with pytest.raises(PredictionLogError, match="no logged predictions"):
        _export(tmp_path / "log", output, end=NOW - timedelta(hours=1))
    assert list(tmp_path.iterdir()) == [tmp_path / "log"]

    output.write_text("existing")
    with pytest.raises(PredictionLogError, match="already exists"):
        _export(tmp_path / "log", output)
    assert output.read_text() == "existing"


def test_export_rejects_corrupt_entries(tmp_path):
    _append(PredictionLog(tmp_path / "log", 30), 1.0)
    with (tmp_path / "log/predictions-2026-12-26.jsonl").open("a") as stream:
        stream.write("{broken\n")
    with pytest.raises(PredictionLogError, match="invalid entry at .*:2"):
        _export(tmp_path / "log", tmp_path / "current.csv")


def test_export_command(tmp_path, capsys):
    _append(PredictionLog(tmp_path / "log", 30), 1.0)
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps(CONTRACT))
    arguments = [
        "export",
        f"--log-dir={tmp_path / 'log'}",
        f"--contract={contract}",
        "--window-start=2026-12-26T00:00:00+00:00",
        f"--output={tmp_path / 'current.csv'}",
    ]
    assert main([*arguments, "--window-end=2026-12-27T00:00:00"]) == 2
    assert "UTC offset" in capsys.readouterr().err
    assert main([*arguments, "--window-end=2026-12-27T00:00:00+00:00"]) == 0
    assert "exported 1 predictions" in capsys.readouterr().out
