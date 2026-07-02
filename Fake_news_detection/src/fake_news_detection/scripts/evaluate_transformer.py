"""Evaluate the fine-tuned transformer checkpoint on the held-out test set."""

from __future__ import annotations

import sys
from pathlib import Path

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import numpy as np
import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.evaluation.metrics import compute_classification_metrics, metric_dict, plot_confusion_matrix
from fake_news_detection.models.transformer import load_transformer_bundle, predict_transformer_probabilities
from fake_news_detection.utils import ensure_dir, get_device, save_json, setup_logging


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    test_frame = pd.read_csv("data/processed/test.csv")
    x_test = test_frame["clean_text"].astype(str).tolist()
    y_test = test_frame["label_id"].astype(int).to_numpy()

    model, tokenizer = load_transformer_bundle("outputs/models/transformer/best_model")
    device = get_device()
    model.to(device)

    probabilities = predict_transformer_probabilities(
        model, tokenizer, x_test, device=device, max_length=config.transformer.max_length, batch_size=32
    )
    predictions = probabilities.argmax(axis=1)
    scores = probabilities[:, 1]

    metrics = compute_classification_metrics(y_test, predictions, scores)

    metrics_dir = ensure_dir("outputs/metrics")
    figures_dir = ensure_dir("reports/figures")
    save_json(metric_dict(metrics), metrics_dir / "transformer_metrics.json")
    np.save(metrics_dir / "transformer_test_predictions.npy", predictions)
    np.save(metrics_dir / "transformer_test_scores.npy", scores)
    plot_confusion_matrix(y_test, predictions, save_path=figures_dir / "transformer_confusion_matrix.png")

    print(metric_dict(metrics))


if __name__ == "__main__":
    main()
