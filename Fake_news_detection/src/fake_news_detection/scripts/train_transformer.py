"""Fine-tune a BERT-style classifier on the fake news dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.models.transformer import TextClassificationDataset, build_tokenizer, build_transformer_model
from fake_news_detection.training.experiment_tracking import LocalExperimentTracker
from fake_news_detection.training.trainer import TransformerTrainer
from fake_news_detection.utils import ensure_dir, seed_everything, setup_logging


def main() -> None:
    setup_logging()
    config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")
    seed_everything(config.data.random_state)
    train_frame = pd.read_csv("data/processed/train.csv")
    validation_frame = pd.read_csv("data/processed/validation.csv")

    tokenizer = build_tokenizer(config.transformer.model_name)
    num_labels = int(max(train_frame["label_id"].max(), validation_frame["label_id"].max()) + 1)
    model = build_transformer_model(
        config.transformer.model_name,
        num_labels=num_labels,
        dropout=config.transformer.dropout,
        freeze_encoder=config.transformer.freeze_encoder,
    )

    train_dataset = TextClassificationDataset(train_frame["clean_text"].astype(str).tolist(), train_frame["label_id"].astype(int).tolist(), tokenizer, config.transformer.max_length)
    validation_dataset = TextClassificationDataset(validation_frame["clean_text"].astype(str).tolist(), validation_frame["label_id"].astype(int).tolist(), tokenizer, config.transformer.max_length)

    train_loader = DataLoader(train_dataset, batch_size=config.training.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=config.training.batch_size, shuffle=False)

    trainer = TransformerTrainer(model=model, config=config.training, output_dir="outputs/models/transformer")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    total_steps = max(len(train_loader) * config.training.epochs, 1)
    warmup_steps = int(total_steps * config.training.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    tracker = LocalExperimentTracker("runs")
    run = tracker.start_run("bert_fake_news")
    tracker.log_params({"model_name": config.transformer.model_name, "epochs": config.training.epochs, "batch_size": config.training.batch_size})

    history = trainer.train(train_loader, validation_loader, optimizer, scheduler)
    ensure_dir("outputs/metrics")
    # trainer.train() already persisted the best-F1 epoch's model weights to best_model/;
    # only the tokenizer still needs to be added so the checkpoint directory is self-contained.
    tokenizer.save_pretrained("outputs/models/transformer/best_model")
    tracker.log_metrics({"best_val_f1": max(history.val_f1) if history.val_f1 else 0.0})


if __name__ == "__main__":
    main()
