"""Train TF-IDF baseline models and export metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.evaluation.metrics import metric_dict, plot_confusion_matrix
from fake_news_detection.models.baseline import BaselineBundle, evaluate_baseline_model, save_baseline_bundle, train_baseline_models
from fake_news_detection.utils import ensure_dir, save_json, setup_logging


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    train_frame = pd.read_csv("data/processed/train.csv")
    validation_frame = pd.read_csv("data/processed/validation.csv")
    test_frame = pd.read_csv("data/processed/test.csv")
    x_train = train_frame["clean_text"].astype(str).tolist()
    y_train = train_frame["label_id"].astype(int).tolist()
    x_test = test_frame["clean_text"].astype(str).tolist()
    y_test = test_frame["label_id"].astype(int).tolist()

    trained_models = train_baseline_models(x_train, y_train, config.baseline)
    output_dir = ensure_dir("outputs/models/baselines")
    metrics_dir = ensure_dir("outputs/metrics")
    figures_dir = ensure_dir("reports/figures")

    summary: dict[str, dict[str, float | None]] = {}
    for name, bundle in trained_models.items():
        model_path = output_dir / f"{name}.joblib"
        save_baseline_bundle(bundle, model_path)
        metrics, predictions, _ = evaluate_baseline_model(bundle, x_test, y_test)
        summary[name] = metric_dict(metrics)
        plot_confusion_matrix(y_test, predictions, save_path=figures_dir / f"{name}_confusion_matrix.png")

    save_json(summary, metrics_dir / "baseline_metrics.json")


if __name__ == "__main__":
    main()
