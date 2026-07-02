"""PyTorch training loop for transformer models."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from fake_news_detection.config import TrainingConfig
from fake_news_detection.evaluation.metrics import ClassificationMetrics, compute_classification_metrics
from fake_news_detection.utils import ensure_dir, get_device

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingHistory:
    epochs: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    val_f1: list[float] = field(default_factory=list)


class TransformerTrainer:
    """Train and evaluate transformer classifiers with checkpoint saving."""

    def __init__(
        self,
        model: torch.nn.Module,
        config: TrainingConfig | None = None,
        output_dir: str | Path = "outputs",
        device: str | None = None,
    ) -> None:
        self.model = model
        self.config = config or TrainingConfig()
        self.output_dir = ensure_dir(output_dir)
        self.device = device or get_device()
        self.history = TrainingHistory()
        self.model.to(self.device)

    def _move_batch_to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.to(self.device) for key, value in batch.items()}

    def evaluate(self, data_loader: DataLoader) -> tuple[ClassificationMetrics, float, np.ndarray, np.ndarray]:
        self.model.eval()
        total_loss = 0.0
        predictions: list[np.ndarray] = []
        probabilities: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        loss_function = torch.nn.CrossEntropyLoss()

        with torch.no_grad():
            for batch in data_loader:
                batch = self._move_batch_to_device(batch)
                outputs = self.model(**batch)
                loss = outputs.loss if outputs.loss is not None else loss_function(outputs.logits, batch["labels"])
                total_loss += float(loss.item())
                batch_probabilities = torch.softmax(outputs.logits, dim=-1)
                probabilities.append(batch_probabilities.detach().cpu().numpy())
                predictions.append(batch_probabilities.argmax(dim=-1).detach().cpu().numpy())
                targets.append(batch["labels"].detach().cpu().numpy())

        y_true = np.concatenate(targets) if targets else np.array([])
        y_pred = np.concatenate(predictions) if predictions else np.array([])
        y_score = np.concatenate(probabilities)[:, 1] if probabilities and probabilities[0].shape[1] > 1 else None
        metrics = compute_classification_metrics(y_true, y_pred, y_score)
        average_loss = total_loss / max(len(data_loader), 1)
        return metrics, average_loss, y_pred, y_score if y_score is not None else np.array([])

    def train(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None = None,
    ) -> TrainingHistory:
        loss_function = torch.nn.CrossEntropyLoss()
        best_f1 = -1.0
        best_path = self.output_dir / "best_model"
        patience = 0

        log_every = max(len(train_loader) // 10, 1)
        for epoch in range(self.config.epochs):
            self.model.train()
            running_loss = 0.0
            epoch_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                batch = self._move_batch_to_device(batch)
                outputs = self.model(**batch)
                loss = outputs.loss if outputs.loss is not None else loss_function(outputs.logits, batch["labels"])
                loss = loss / self.config.gradient_accumulation_steps
                loss.backward()
                running_loss += float(loss.item())

                if step % self.config.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % log_every == 0 or step == len(train_loader):
                    elapsed = time.perf_counter() - epoch_start
                    logger.info(
                        "epoch %d/%d step %d/%d running_loss=%.4f elapsed=%.1fs",
                        epoch + 1,
                        self.config.epochs,
                        step,
                        len(train_loader),
                        running_loss / step,
                        elapsed,
                    )

            validation_metrics, validation_loss, _, _ = self.evaluate(validation_loader)
            self.history.epochs.append(epoch + 1)
            self.history.train_loss.append(running_loss / max(len(train_loader), 1))
            self.history.val_loss.append(validation_loss)
            self.history.val_accuracy.append(validation_metrics.accuracy)
            self.history.val_f1.append(validation_metrics.f1)
            logger.info(
                "epoch %d complete: val_loss=%.4f val_accuracy=%.4f val_f1=%.4f",
                epoch + 1,
                validation_loss,
                validation_metrics.accuracy,
                validation_metrics.f1,
            )

            if validation_metrics.f1 > best_f1:
                best_f1 = validation_metrics.f1
                patience = 0
                self.save_checkpoint(best_path)
            else:
                patience += 1
                if patience >= self.config.early_stopping_patience:
                    logger.info("early stopping triggered after epoch %d", epoch + 1)
                    break

        return self.history

    def save_checkpoint(self, path: str | Path) -> None:
        path = ensure_dir(path)
        self.model.save_pretrained(path)
