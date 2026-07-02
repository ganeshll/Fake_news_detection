"""Bias analysis utilities for subgroup evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from fake_news_detection.evaluation.metrics import compute_classification_metrics


@dataclass(slots=True)
class BiasReport:
    grouped_metrics: pd.DataFrame
    metric_gap: float


class BiasAnalyzer:
    """Compute performance across groups or text-length buckets."""

    def evaluate_group_bias(
        self,
        frame: pd.DataFrame,
        group_column: str,
        label_column: str,
        prediction_column: str,
        score_column: str | None = None,
    ) -> BiasReport:
        rows: list[dict[str, float | str]] = []
        for group_value, group_frame in frame.groupby(group_column, observed=False):
            metrics = compute_classification_metrics(
                group_frame[label_column].to_numpy(),
                group_frame[prediction_column].to_numpy(),
                group_frame[score_column].to_numpy() if score_column and score_column in group_frame.columns else None,
            )
            rows.append({"group": str(group_value), **asdict(metrics)})
        grouped_metrics = pd.DataFrame(rows)
        metric_gap = float(grouped_metrics["f1"].max() - grouped_metrics["f1"].min()) if not grouped_metrics.empty else 0.0
        return BiasReport(grouped_metrics=grouped_metrics, metric_gap=metric_gap)

    def evaluate_length_bias(
        self,
        texts: Iterable[str],
        labels: np.ndarray,
        predictions: np.ndarray,
        bins: int = 4,
    ) -> BiasReport:
        frame = pd.DataFrame({"text": list(texts), "label": labels, "prediction": predictions})
        frame["length"] = frame["text"].str.split().map(len)
        frame["group"] = pd.qcut(frame["length"], q=bins, duplicates="drop")
        return self.evaluate_group_bias(frame, "group", "label", "prediction")
