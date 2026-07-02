"""Transformer model utilities for BERT-style classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from fake_news_detection.utils import ensure_dir


@dataclass(slots=True)
class TransformerInputs:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor | None = None


class TextClassificationDataset(Dataset[dict[str, torch.Tensor]]):
    """PyTorch dataset for transformer text classification.

    Tokenizes the full text list once up front (a single batched call to the
    fast tokenizer) instead of per-sample in __getitem__, which otherwise
    serializes CPU tokenization with GPU compute and dominates step time.
    """

    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer: Any, max_length: int = 256) -> None:
        encoding = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.encoding = encoding
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return self.encoding["input_ids"].size(0)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.encoding.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def build_tokenizer(model_name: str) -> Any:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_transformer_model(
    model_name: str,
    num_labels: int,
    dropout: float = 0.1,
    freeze_encoder: bool = False,
) -> AutoModelForSequenceClassification:
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=num_labels,
        hidden_dropout_prob=dropout,
        attention_probs_dropout_prob=dropout,
    )
    model = AutoModelForSequenceClassification.from_pretrained(model_name, config=config)
    if freeze_encoder:
        base_model = getattr(model, model.base_model_prefix, None)
        if base_model is not None:
            for parameter in base_model.parameters():
                parameter.requires_grad = False
    return model


def predict_transformer_probabilities(
    model: AutoModelForSequenceClassification,
    tokenizer: Any,
    texts: list[str],
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 16,
) -> np.ndarray:
    model.eval()
    model.to(device)
    probabilities: list[np.ndarray] = []
    for start_index in range(0, len(texts), batch_size):
        batch_texts = texts[start_index : start_index + batch_size]
        encoded = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoded)
            batch_probabilities = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()
        probabilities.append(batch_probabilities)
    return np.vstack(probabilities)


def predict_transformer_labels(
    model: AutoModelForSequenceClassification,
    tokenizer: Any,
    texts: list[str],
    device: str = "cpu",
    max_length: int = 256,
    batch_size: int = 16,
) -> np.ndarray:
    probabilities = predict_transformer_probabilities(model, tokenizer, texts, device, max_length, batch_size)
    return probabilities.argmax(axis=1)


def save_transformer_bundle(model: AutoModelForSequenceClassification, tokenizer: Any, output_dir: str | Path) -> None:
    """Persist a fine-tuned transformer model and its tokenizer."""

    output_dir = ensure_dir(output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def load_transformer_bundle(model_dir: str | Path) -> tuple[AutoModelForSequenceClassification, Any]:
    """Load a fine-tuned transformer checkpoint and tokenizer."""

    model_dir = Path(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    return model, tokenizer
