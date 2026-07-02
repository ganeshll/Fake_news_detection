"""Local experiment tracking for reproducible research runs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from fake_news_detection.utils import ensure_dir, timestamp


@dataclass(slots=True)
class ExperimentRun:
    run_id: str
    started_at: str
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)


class LocalExperimentTracker:
    """Persist metrics, parameters, and artifact paths to the local file system."""

    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = ensure_dir(base_dir)
        self.run: ExperimentRun | None = None

    def start_run(self, run_name: str) -> ExperimentRun:
        run_id = f"{timestamp()}_{run_name}"
        self.run = ExperimentRun(run_id=run_id, started_at=datetime.utcnow().isoformat())
        ensure_dir(self.base_dir / run_id)
        self._persist()
        return self.run

    def log_params(self, params: dict[str, Any]) -> None:
        if self.run is None:
            raise RuntimeError("Run not started")
        self.run.params.update(params)
        self._persist()

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        if self.run is None:
            raise RuntimeError("Run not started")
        self.run.metrics.update(metrics)
        self._persist()

    def log_artifact(self, artifact_path: str | Path) -> None:
        if self.run is None:
            raise RuntimeError("Run not started")
        self.run.artifacts.append(str(artifact_path))
        self._persist()

    def _persist(self) -> None:
        if self.run is None:
            return
        run_dir = self.base_dir / self.run.run_id
        ensure_dir(run_dir)
        payload = {
            "run_id": self.run.run_id,
            "started_at": self.run.started_at,
            "params": self.run.params,
            "metrics": self.run.metrics,
            "artifacts": self.run.artifacts,
        }
        with (run_dir / "run.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
