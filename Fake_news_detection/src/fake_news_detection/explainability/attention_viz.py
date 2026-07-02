"""Attention visualization utilities for transformer models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from fake_news_detection.utils import ensure_dir


def compute_cls_attention_scores(model: Any, tokenizer: Any, text: str, device: str = "cpu", max_length: int = 256) -> tuple[list[str], np.ndarray]:
    """Return token strings and averaged CLS attention scores across heads and layers."""

    model.eval()
    model.to(device)
    # The "sdpa" attention implementation (default in recent transformers versions) does
    # not populate output_attentions; switch to "eager" so attention weights are returned.
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        outputs = model(**encoded, output_attentions=True)
    attentions = outputs.attentions
    if not attentions:
        raise ValueError("Model did not return attention tensors")
    stacked = torch.stack([layer_attention.squeeze(0).mean(dim=0) for layer_attention in attentions])
    cls_attention = stacked.mean(dim=0)[0].detach().cpu().numpy()
    token_ids = encoded["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(token_ids)
    return tokens, cls_attention[: len(tokens)]


def plot_attention_scores(
    model: Any,
    tokenizer: Any,
    text: str,
    save_path: str | Path | None = None,
    device: str = "cpu",
    max_length: int = 256,
) -> plt.Figure:
    tokens, scores = compute_cls_attention_scores(model, tokenizer, text, device=device, max_length=max_length)
    figure, axis = plt.subplots(figsize=(max(8, len(tokens) * 0.45), 3.5))
    axis.bar(range(len(tokens)), scores, color="#2C7FB8")
    axis.set_xticks(range(len(tokens)))
    axis.set_xticklabels(tokens, rotation=90)
    axis.set_ylabel("CLS attention")
    axis.set_title("Transformer Attention Visualization")
    figure.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        ensure_dir(save_path.parent)
        figure.savefig(save_path, dpi=300, bbox_inches="tight")
    return figure
