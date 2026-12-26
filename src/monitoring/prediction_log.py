"""Opt-in, append-only log of served predictions for offline drift analysis.

Each served record becomes one JSON line in a UTC-dated file. Only features the
deployed model recognises are stored, together with the prediction and the exact
model/run identity; unknown request fields, headers, and credentials never are.
The files hold transaction data, so they are owner-only and expire after a
configured number of days.

``python -m src.monitoring.prediction_log export`` turns a time window for one
immutable model into the ``--current`` CSV expected by ``src.monitoring.drift``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
import threading
from collections.abc import Collection, Iterator, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from src.monitoring.drift import (
    MonitoringContract,
    MonitoringContractError,
    load_monitoring_contract,
)

SCHEMA_VERSION = 1
_FILE_PATTERN = re.compile(r"^predictions-(\d{4}-\d{2}-\d{2})\.jsonl$")


class PredictionLogError(RuntimeError):
    """The prediction log could not be read or exported."""


def _file_name(day: date) -> str:
    return f"predictions-{day.isoformat()}.jsonl"


def _dated_files(directory: Path) -> list[tuple[date, Path]]:
    files = []
    for path in directory.iterdir():
        match = _FILE_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            files.append((date.fromisoformat(match.group(1)), path))
    return sorted(files)


class PredictionLog:
    """Thread-safe daily JSONL writer for a single API process."""

    def __init__(self, directory: Path, retention_days: int) -> None:
        if retention_days < 1:
            raise ValueError("prediction log retention must be at least one day")
        self.directory = directory
        self.retention_days = retention_days
        self._lock = threading.Lock()
        self._pruned_on: date | None = None

    def append(
        self,
        *,
        records: Sequence[Mapping[str, Any]],
        predictions: Sequence[Mapping[str, Any]],
        feature_names: Collection[str],
        model_name: str,
        model_version: str,
        run_id: str,
        request_id: str,
        now: datetime | None = None,
    ) -> None:
        """Persist one served batch with a single write; raise ``OSError`` on failure."""
        if len(records) != len(predictions):
            raise ValueError("prediction log requires one prediction per record")
        served_at = (now or datetime.now(UTC)).astimezone(UTC)
        lines = []
        for index, (record, prediction) in enumerate(zip(records, predictions, strict=True)):
            entry = {
                "schema_version": SCHEMA_VERSION,
                "served_at": served_at.isoformat(),
                "request_id": request_id,
                "record_index": index,
                "model_name": model_name,
                "model_version": model_version,
                "run_id": run_id,
                "features": {
                    name: value
                    for name, value in record.items()
                    if name in feature_names and value is not None
                },
                "prediction": dict(prediction),
            }
            lines.append(json.dumps(entry, sort_keys=True, allow_nan=False) + "\n")
        payload = "".join(lines).encode()

        with self._lock:
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._prune(served_at.date())
            descriptor = os.open(
                self.directory / _file_name(served_at.date()),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                size = os.fstat(descriptor).st_size
                try:
                    if os.write(descriptor, payload) != len(payload):
                        raise OSError("short write to prediction log")
                except OSError:
                    os.ftruncate(descriptor, size)  # never leave half a line behind
                    raise
            finally:
                os.close(descriptor)

    def _prune(self, today: date) -> None:
        if self._pruned_on == today:
            return
        oldest_kept = today - timedelta(days=self.retention_days - 1)
        for day, path in _dated_files(self.directory):
            if day < oldest_kept:
                path.unlink(missing_ok=True)
        self._pruned_on = today


def _parse_time(value: str, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise PredictionLogError(f"{label} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise PredictionLogError(f"{label} must include a UTC offset")
    return parsed.astimezone(UTC)


def _entries(directory: Path, start: datetime, end: datetime) -> Iterator[dict[str, Any]]:
    if not directory.is_dir():
        raise PredictionLogError(f"prediction log directory does not exist: {directory}")
    for day, path in _dated_files(directory):
        if not start.date() <= day <= end.date():
            continue
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, start=1):
                try:
                    entry = json.loads(line)
                    served_at = datetime.fromisoformat(entry["served_at"])
                    if entry["schema_version"] != SCHEMA_VERSION:
                        raise ValueError("unsupported schema version")
                    if not isinstance(entry["features"], dict) or not isinstance(
                        entry["prediction"], dict
                    ):
                        raise ValueError("invalid entry structure")
                except (KeyError, TypeError, ValueError) as exc:
                    raise PredictionLogError(f"invalid entry at {path.name}:{number}") from exc
                if start <= served_at <= end:
                    yield entry


def export_window(
    directory: Path,
    contract: MonitoringContract,
    start: datetime,
    end: datetime,
    output: Path,
) -> int:
    """Write contract columns for one immutable model to a new CSV; return the row count.

    Every contract feature gets a column even when no client sent it, so the
    drift report sees it as missing values instead of an absent column.
    """
    if start > end:
        raise PredictionLogError("window start must not be after its end")
    schema, model = contract.schema, contract.provenance
    outputs = {
        schema.probability_column: "fraud_probability",
        schema.decision_column: "fraud_prediction",
    }
    prediction_columns = {column: key for column, key in outputs.items() if column is not None}
    columns = [*schema.feature_names, *prediction_columns]
    identity = (model.model_name, model.model_version, model.run_id)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise PredictionLogError(f"output already exists: {output}")
    rows = 0
    descriptor, temporary_name = tempfile.mkstemp(dir=output.parent, prefix=f".{output.name}.")
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for entry in _entries(directory, start, end):
                if (entry["model_name"], entry["model_version"], entry["run_id"]) != identity:
                    continue
                row = dict(entry["features"])
                for column, key in prediction_columns.items():
                    row[column] = entry["prediction"].get(key)
                writer.writerow(row)
                rows += 1
        if rows == 0:
            raise PredictionLogError("no logged predictions for this model in the window")
        os.link(temporary, output)  # fails instead of replacing a concurrent output
    finally:
        temporary.unlink(missing_ok=True)
    return rows


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Work with the served-prediction log.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write a drift-report CSV for one time window")
    export.add_argument("--log-dir", type=Path, required=True)
    export.add_argument("--contract", type=Path, required=True)
    export.add_argument("--window-start", required=True)
    export.add_argument("--window-end", required=True)
    export.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        rows = export_window(
            args.log_dir,
            load_monitoring_contract(args.contract),
            _parse_time(args.window_start, "window start"),
            _parse_time(args.window_end, "window end"),
            args.output,
        )
    except (MonitoringContractError, PredictionLogError, OSError) as exc:
        print(f"prediction log export failed: {exc}", file=sys.stderr)
        return 2
    print(f"exported {rows} predictions to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
