"""Orchestrate the research experiments and summarize results."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.evaluation.bias import BiasAnalyzer
from fake_news_detection.evaluation.metrics import metric_dict
from fake_news_detection.evaluation.robustness import evaluate_robustness
from fake_news_detection.models.baseline import evaluate_baseline_model, load_baseline_bundle
from fake_news_detection.utils import save_json, setup_logging

BASELINE_NAMES = ["logistic_regression", "naive_bayes", "svm"]


def main() -> None:
    setup_logging()
    test_frame = pd.read_csv("data/processed/test.csv")
    x_test = test_frame["clean_text"].astype(str).tolist()
    y_test = test_frame["label_id"].astype(int).tolist()

    results: dict[str, dict[str, float | None]] = {}
    analyzer = BiasAnalyzer()
    for name in BASELINE_NAMES:
        bundle = load_baseline_bundle(f"outputs/models/baselines/{name}.joblib")
        metrics, predictions, _ = evaluate_baseline_model(bundle, x_test, y_test)
        results[name] = metric_dict(metrics)

        robustness = evaluate_robustness(lambda texts: bundle.pipeline.predict(texts), x_test, y_test)
        results[f"{name}_robustness"] = {
            "clean_f1": robustness.clean_metrics.f1,
            "adversarial_f1": robustness.adversarial_metrics.f1,
            "degradation": robustness.degradation,
        }

        bias_report = analyzer.evaluate_length_bias(x_test, test_frame["label_id"].to_numpy(), predictions)
        results[f"{name}_bias"] = {
            "metric_gap": bias_report.metric_gap,
            "grouped_metrics": bias_report.grouped_metrics.to_dict(orient="records"),
        }

    save_json(results, "outputs/metrics/research_summary.json")


if __name__ == "__main__":
    main()
