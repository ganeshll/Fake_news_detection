"""Shared utilities used across the project."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
except Exception:  # pragma: no cover - sklearn may be unavailable in lightweight checks
    pass

try:
    import torch
except Exception:  # pragma: no cover - torch may be unavailable in lightweight checks
    torch = None


def setup_logging(level: int = logging.INFO) -> None:
    """Configure a consistent logging format for scripts and notebooks."""

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and Torch for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def save_json(payload: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        if is_dataclass(payload):
            json.dump(asdict(payload), handle, indent=2)
        else:
            json.dump(payload, handle, indent=2, default=str)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    if torch is not None and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
