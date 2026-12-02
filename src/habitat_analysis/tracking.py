"""Experiment tracking: every run gets a self-contained folder and a mirrored MLflow record.

The run folder is the source of truth (plain files anyone can open). MLflow is a convenience for browsing and
comparing runs side by side (``mlflow ui``); nothing downstream needs MLflow to read the results.

    outputs/runs/<YYYYMMDD-HHMMSS>_<run_name>/
        config.yaml        exact configuration used
        environment.json   git commit, package versions, compute device
        run.log            everything logged during the run
        metrics/*.csv      result tables
"""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # keeps an import-time banner out of run.log
import mlflow  # noqa: E402
import pandas as pd
import yaml

LOGGER_NAME = "habitat_analysis"
TRACKED_PACKAGES = ("numpy", "scipy", "pandas", "torch", "SimpleITK", "scikit-learn", "scikit-image", "mlflow")


@dataclass
class RunTracker:
    run_id: str
    run_dir: Path
    logger: logging.Logger

    def write_table(self, table: pd.DataFrame, relative_path: str) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        self.logger.info("Wrote %s (%d rows)", relative_path, len(table))
        return path

    def write_json(self, content: object, relative_path: str) -> Path:
        path = self.run_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content, indent=2, default=_json_default))
        return path

    def log_metrics(self, metrics: dict[str, float]) -> None:
        finite = {k: float(v) for k, v in metrics.items() if v is not None and pd.notna(v)}
        if finite:
            mlflow.log_metrics(finite)


def _json_default(value: object) -> object:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def flatten_config(config: dict, prefix: str = "") -> dict[str, str]:
    flat = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat |= flatten_config(value, f"{name}.")
        else:
            flat[name] = str(value)
    return flat


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_description(extra: dict | None = None) -> dict:
    packages = {}
    for name in TRACKED_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    status = _git("status", "--porcelain")
    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_has_uncommitted_changes": bool(status) if status is not None else None,
        "packages": packages,
        **(extra or {}),
    }


class _ReadableFormatter(logging.Formatter):
    """Time and message only; the level is shown only for warnings and errors."""

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if record.levelno >= logging.WARNING:
            time_part, _, message = text.partition("  ")
            return f"{time_part}  {record.levelname}: {message}"
        return text


def _configure_logger(log_path: Path, level: str) -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False
    for handler, date_format in ((logging.FileHandler(log_path, encoding="utf-8"), "%Y-%m-%d %H:%M:%S"),
                                 (logging.StreamHandler(sys.stdout), "%H:%M:%S")):
        handler.setFormatter(_ReadableFormatter("%(asctime)s  %(message)s", date_format))
        logger.addHandler(handler)
    for noisy in ("mlflow", "alembic"):  # database setup chatter, not about the experiment
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logger


def sqlite_tracking_uri(database_path: Path) -> str:
    return "sqlite:///" + database_path.resolve().as_posix()


@contextmanager
def start_run(
    run_name: str,
    config: dict,
    runs_dir: Path,
    mlflow_database: Path,
    experiment_name: str,
    environment_extra: dict | None = None,
    log_level: str = "INFO",
) -> Iterator[RunTracker]:
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{run_name}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = _configure_logger(run_dir / "run.log", log_level)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    environment = environment_description(environment_extra)
    (run_dir / "environment.json").write_text(json.dumps(environment, indent=2))

    mlflow_database.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(sqlite_tracking_uri(mlflow_database))
    if mlflow.get_experiment_by_name(experiment_name) is None:
        artifact_root = (mlflow_database.parent / "mlflow_artifacts").resolve()
        mlflow.create_experiment(experiment_name, artifact_location=artifact_root.as_uri())
    mlflow.set_experiment(experiment_name)

    tracker = RunTracker(run_id, run_dir, logger)
    logger.info("Run %s started; folder %s", run_id, run_dir)
    with mlflow.start_run(run_name=run_id) as active_run:
        mlflow.log_params(flatten_config(config))
        mlflow.set_tags({"run_folder": str(run_dir.resolve()), "git_commit": str(environment["git_commit"]),
                         "device": str((environment_extra or {}).get("device"))})
        try:
            yield tracker
        except BaseException:
            logger.exception("Run %s failed", run_id)
            mlflow.set_tag("run_status", "failed")
            raise
        finally:
            for name in ("config.yaml", "environment.json", "run.log"):
                mlflow.log_artifact(str(run_dir / name))
            if (run_dir / "metrics").exists():
                mlflow.log_artifacts(str(run_dir / "metrics"), artifact_path="metrics")
            logger.info("Run %s finished (MLflow run %s)", run_id, active_run.info.run_id)
