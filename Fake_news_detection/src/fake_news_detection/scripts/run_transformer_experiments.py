"""Robustness, bias, and compression analysis for the fine-tuned transformer."""

from __future__ import annotations

import sys
from pathlib import Path

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.evaluation.bias import BiasAnalyzer
from fake_news_detection.evaluation.compression import compare_compression
from fake_news_detection.evaluation.robustness import evaluate_robustness
from fake_news_detection.models.transformer import load_transformer_bundle, predict_transformer_labels
from fake_news_detection.utils import ensure_dir, get_device, save_json, setup_logging

# Robustness/bias run on a stratified subsample of the test set: the full 8,980-row
# test set would require several extra full-model forward passes (clean + perturbed),
# which is unnecessary for a stable estimate of degradation/gap.
SAMPLE_SIZE = 1500


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    test_frame = pd.read_csv("data/processed/test.csv")
    sample = test_frame.sample(n=min(SAMPLE_SIZE, len(test_frame)), random_state=config.data.random_state).reset_index(drop=True)
    x_sample = sample["clean_text"].astype(str).tolist()
    y_sample = sample["label_id"].astype(int).to_numpy()

    model, tokenizer = load_transformer_bundle("outputs/models/transformer/best_model")
    device = get_device()
    model.to(device)

    def predict_fn(texts: list[str]):
        return predict_transformer_labels(model, tokenizer, texts, device=device, max_length=config.transformer.max_length, batch_size=32)

    predictions = predict_fn(x_sample)

    robustness = evaluate_robustness(predict_fn, x_sample, y_sample)
    bias_report = BiasAnalyzer().evaluate_length_bias(x_sample, y_sample, predictions)

    # Dynamic quantization is a CPU-only technique in PyTorch, so the "original" side of
    # the comparison must also run on CPU for the latency numbers to be comparable.
    inputs = tokenizer(x_sample[:1], return_tensors="pt", padding=True, truncation=True, max_length=config.transformer.max_length)
    compression = compare_compression(model.cpu(), {key: value for key, value in inputs.items()})
    model.to(device)

    results = {
        "sample_size": len(x_sample),
        "robustness": {
            "clean_f1": robustness.clean_metrics.f1,
            "adversarial_f1": robustness.adversarial_metrics.f1,
            "degradation": robustness.degradation,
        },
        "bias": {
            "metric_gap": bias_report.metric_gap,
            "grouped_metrics": bias_report.grouped_metrics.to_dict(orient="records"),
        },
        "compression": {
            "original_size_mb": compression.original_size_mb,
            "compressed_size_mb": compression.compressed_size_mb,
            "original_latency_ms": compression.original_latency_ms,
            "compressed_latency_ms": compression.compressed_latency_ms,
            "speedup": compression.speedup,
        },
    }

    ensure_dir("outputs/metrics")
    save_json(results, "outputs/metrics/transformer_research_summary.json")
    print(results)


if __name__ == "__main__":
    main()
