"""Configuration dataclasses and loading helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class DataConfig:
    """Dataset and preprocessing settings."""

    dataset_path: str = "data/raw/news.csv"
    text_column: str = "text"
    title_column: str = "title"
    label_column: str = "label"
    id_column: str | None = None
    text_column_candidates: tuple[str, ...] = ("text", "content", "article", "body", "news_text", "news_content")
    title_column_candidates: tuple[str, ...] = ("title", "headline", "news_title")
    label_column_candidates: tuple[str, ...] = ("label", "class", "target", "is_fake", "fake", "category")
    validation_size: float = 0.1
    test_size: float = 0.2
    random_state: int = 42
    max_text_length: int = 512
    lowercase: bool = True
    remove_urls: bool = True
    remove_mentions: bool = False
    normalize_whitespace: bool = True


@dataclass(slots=True)
class BaselineConfig:
    """TF-IDF baseline settings."""

    max_features: int = 25000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    max_df: float = 0.95


@dataclass(slots=True)
class TransformerConfig:
    """Transformer fine-tuning settings."""

    model_name: str = "bert-base-uncased"
    max_length: int = 256
    dropout: float = 0.1
    freeze_encoder: bool = False


@dataclass(slots=True)
class TrainingConfig:
    """Optimization and checkpoint settings."""

    output_dir: str = "outputs"
    batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 3
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    early_stopping_patience: int = 2
    use_fp16: bool = True


@dataclass(slots=True)
class ProjectConfig:
    """Top-level configuration bundle."""

    data: DataConfig = field(default_factory=DataConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if hasattr(instance, key):
            current = getattr(instance, key)
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Load configuration from YAML if available, otherwise use defaults."""

    config = ProjectConfig()
    if path is None:
        return config

    config_path = Path(path)
    if not config_path.exists():
        return config

    with config_path.open("r", encoding="utf-8") as handle:
        raw_config = yaml.safe_load(handle) or {}

    if "data" in raw_config:
        _merge_dataclass(config.data, raw_config["data"])
    if "baseline" in raw_config:
        _merge_dataclass(config.baseline, raw_config["baseline"])
    if "transformer" in raw_config:
        _merge_dataclass(config.transformer, raw_config["transformer"])
    if "training" in raw_config:
        _merge_dataclass(config.training, raw_config["training"])
    return config
