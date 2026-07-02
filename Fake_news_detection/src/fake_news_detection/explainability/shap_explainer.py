"""SHAP-based explainability for transformer classifiers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import shap
except Exception:  # pragma: no cover - SHAP may not be available in lightweight validation
    shap = None

from fake_news_detection.utils import ensure_dir


def build_shap_explainer(
    predict_fn: Any,
    tokenizer: Any,
    background_texts: list[str] | None = None,
) -> Any:
    """Construct a SHAP text explainer for Hugging Face-style tokenizers."""

    if shap is None:
        raise ImportError("shap is required for explainability")
    masker = shap.maskers.Text(tokenizer)
    if background_texts is not None and len(background_texts) > 0:
        return shap.Explainer(predict_fn, masker, output_names=None)
    return shap.Explainer(predict_fn, masker, output_names=None)


def explain_texts_with_shap(explainer: Any, texts: list[str]) -> Any:
    return explainer(texts)


def save_shap_text_plot(explanation: Any, output_path: str | Path) -> None:
    if shap is None:
        raise ImportError("shap is required for explainability")
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    shap.plots.text(explanation[0], display=False)
    shap.save_html(str(output_path), shap.force_plot(explanation[0].base_values, explanation[0].values, explanation[0].data))


def predict_proba_from_model(model: Any, tokenizer: Any, texts: list[str], device: str = "cpu", max_length: int = 256) -> np.ndarray:
    from fake_news_detection.models.transformer import predict_transformer_probabilities

    return predict_transformer_probabilities(model, tokenizer, texts, device=device, max_length=max_length)
