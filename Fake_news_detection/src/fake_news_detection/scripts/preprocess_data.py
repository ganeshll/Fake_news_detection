"""Preprocess the raw dataset and create train/validation/test splits."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.data.preprocessing import PreprocessConfig, load_tabular_dataset, preprocess_dataframe, split_dataset
from fake_news_detection.utils import save_json, setup_logging


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    preprocess_config = PreprocessConfig(
        text_column=config.data.text_column,
        title_column=config.data.title_column,
        label_column=config.data.label_column,
        lowercase=config.data.lowercase,
        remove_urls=config.data.remove_urls,
        remove_mentions=config.data.remove_mentions,
        normalize_whitespace=config.data.normalize_whitespace,
        max_text_length=config.data.max_text_length,
    )
    frame = load_tabular_dataset(config.data.dataset_path)
    processed = preprocess_dataframe(frame, preprocess_config)
    train_frame, validation_frame, test_frame = split_dataset(
        processed,
        label_column="label_id",
        validation_size=config.data.validation_size,
        test_size=config.data.test_size,
        random_state=config.data.random_state,
    )
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_frame.to_csv(output_dir / "train.csv", index=False)
    validation_frame.to_csv(output_dir / "validation.csv", index=False)
    test_frame.to_csv(output_dir / "test.csv", index=False)
    save_json(processed.attrs.get("label_map", {}), output_dir / "label_map.json")


if __name__ == "__main__":
    main()
