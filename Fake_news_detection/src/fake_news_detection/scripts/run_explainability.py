"""Generate SHAP token-attribution and attention-visualization figures for sample articles."""

from __future__ import annotations

import sys
from pathlib import Path

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import pandas as pd

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.explainability.attention_viz import plot_attention_scores
from fake_news_detection.explainability.shap_explainer import build_shap_explainer, explain_texts_with_shap
from fake_news_detection.models.transformer import load_transformer_bundle, predict_transformer_probabilities
from fake_news_detection.utils import ensure_dir, get_device, setup_logging

NUM_SAMPLES = 3


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    test_frame = pd.read_csv("data/processed/test.csv")
    sample = test_frame.sample(n=NUM_SAMPLES, random_state=config.data.random_state).reset_index(drop=True)
    texts = sample["clean_text"].astype(str).tolist()

    model, tokenizer = load_transformer_bundle("outputs/models/transformer/best_model")
    device = get_device()
    model.to(device)

    figures_dir = ensure_dir("reports/figures")

    for index, text in enumerate(texts):
        plot_attention_scores(
            model,
            tokenizer,
            text[:400],
            save_path=figures_dir / f"attention_sample_{index}.png",
            device=device,
            max_length=64,
        )

    def predict_fn(batch_texts):
        # SHAP passes a numpy array of strings when masking tokens; the tokenizer requires a plain list of str.
        return predict_transformer_probabilities(
            model, tokenizer, [str(text) for text in batch_texts], device=device, max_length=config.transformer.max_length
        )

    background = texts[:1]
    explainer = build_shap_explainer(predict_fn, tokenizer, background_texts=background)
    explanation = explain_texts_with_shap(explainer, [text[:300] for text in texts[:2]])

    import shap

    for index in range(len(explanation)):
        html = shap.plots.text(explanation[index], display=False)
        (figures_dir / f"shap_sample_{index}.html").write_text(html, encoding="utf-8")

    print("Explainability figures written to", figures_dir)


if __name__ == "__main__":
    main()
