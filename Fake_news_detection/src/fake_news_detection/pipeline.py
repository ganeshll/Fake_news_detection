"""End-to-end orchestration for the fake news research workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from fake_news_detection.config import ProjectConfig
from fake_news_detection.data.preprocessing import PreprocessConfig, load_tabular_dataset, preprocess_dataframe, split_dataset
from fake_news_detection.evaluation.bias import BiasAnalyzer
from fake_news_detection.evaluation.compression import compare_compression
from fake_news_detection.evaluation.metrics import metric_dict
from fake_news_detection.evaluation.robustness import evaluate_robustness
from fake_news_detection.explainability.attention_viz import plot_attention_scores
from fake_news_detection.explainability.shap_explainer import build_shap_explainer, explain_texts_with_shap
from fake_news_detection.models.baseline import BaselineBundle, evaluate_baseline_model, save_baseline_bundle, train_baseline_models
from fake_news_detection.models.transformer import TextClassificationDataset, build_tokenizer, build_transformer_model, predict_transformer_probabilities, save_transformer_bundle
from fake_news_detection.training.experiment_tracking import LocalExperimentTracker
from fake_news_detection.training.trainer import TransformerTrainer
from fake_news_detection.utils import ensure_dir, save_json, seed_everything


@dataclass(slots=True)
class PipelineArtifacts:
    processed_frame: pd.DataFrame
    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    test_frame: pd.DataFrame


class FakeNewsResearchPipeline:
    """Coordinate preprocessing, training, evaluation, XAI, and compression."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        seed_everything(self.config.data.random_state)

    def preprocess(self) -> PipelineArtifacts:
        preprocess_config = PreprocessConfig(
            text_column=self.config.data.text_column,
            title_column=self.config.data.title_column,
            label_column=self.config.data.label_column,
            lowercase=self.config.data.lowercase,
            remove_urls=self.config.data.remove_urls,
            remove_mentions=self.config.data.remove_mentions,
            normalize_whitespace=self.config.data.normalize_whitespace,
            max_text_length=self.config.data.max_text_length,
        )
        frame = load_tabular_dataset(self.config.data.dataset_path)
        processed = preprocess_dataframe(frame, preprocess_config)
        train_frame, validation_frame, test_frame = split_dataset(
            processed,
            label_column="label_id",
            validation_size=self.config.data.validation_size,
            test_size=self.config.data.test_size,
            random_state=self.config.data.random_state,
        )
        return PipelineArtifacts(processed, train_frame, validation_frame, test_frame)

    def train_baselines(self, train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> dict[str, dict[str, float | None]]:
        x_train = train_frame["clean_text"].astype(str).tolist()
        y_train = train_frame["label_id"].astype(int).tolist()
        x_test = test_frame["clean_text"].astype(str).tolist()
        y_test = test_frame["label_id"].astype(int).tolist()
        trained_models = train_baseline_models(x_train, y_train, self.config.baseline)
        summaries: dict[str, dict[str, float | None]] = {}
        for name, bundle in trained_models.items():
            metrics, _, _ = evaluate_baseline_model(bundle, x_test, y_test)
            summaries[name] = metric_dict(metrics)
            save_baseline_bundle(bundle, Path("outputs") / "models" / "baselines" / f"{name}.joblib")
        return summaries

    def train_transformer(self, train_frame: pd.DataFrame, validation_frame: pd.DataFrame) -> TransformerTrainer:
        tokenizer = build_tokenizer(self.config.transformer.model_name)
        num_labels = int(max(train_frame["label_id"].max(), validation_frame["label_id"].max()) + 1)
        model = build_transformer_model(
            self.config.transformer.model_name,
            num_labels=num_labels,
            dropout=self.config.transformer.dropout,
            freeze_encoder=self.config.transformer.freeze_encoder,
        )
        train_dataset = TextClassificationDataset(
            train_frame["clean_text"].astype(str).tolist(),
            train_frame["label_id"].astype(int).tolist(),
            tokenizer,
            self.config.transformer.max_length,
        )
        validation_dataset = TextClassificationDataset(
            validation_frame["clean_text"].astype(str).tolist(),
            validation_frame["label_id"].astype(int).tolist(),
            tokenizer,
            self.config.transformer.max_length,
        )
        train_loader = DataLoader(train_dataset, batch_size=self.config.training.batch_size, shuffle=True)
        validation_loader = DataLoader(validation_dataset, batch_size=self.config.training.batch_size, shuffle=False)
        trainer = TransformerTrainer(model=model, config=self.config.training, output_dir="outputs/models/transformer")
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay,
        )
        total_steps = max(len(train_loader) * self.config.training.epochs, 1)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * self.config.training.warmup_ratio),
            num_training_steps=total_steps,
        )
        trainer.train(train_loader, validation_loader, optimizer, scheduler)
        save_transformer_bundle(model, tokenizer, Path("outputs") / "models" / "transformer" / "best_model")
        return trainer

    def explain_transformer(self, model: Any, tokenizer: Any, texts: list[str], background_texts: list[str] | None = None) -> Any:
        def predict_fn(batch_texts: list[str]) -> Any:
            return predict_transformer_probabilities(
                model,
                tokenizer,
                batch_texts,
                device=str(next(model.parameters()).device),
                max_length=self.config.transformer.max_length,
            )

        explainer = build_shap_explainer(predict_fn, tokenizer, background_texts=background_texts)
        return explain_texts_with_shap(explainer, texts)

    def visualize_attention(self, model: Any, tokenizer: Any, text: str, save_path: str | Path | None = None) -> Any:
        return plot_attention_scores(
            model,
            tokenizer,
            text,
            save_path=save_path,
            device=str(next(model.parameters()).device),
            max_length=self.config.transformer.max_length,
        )

    def run_robustness_analysis(self, predict_fn: Any, texts: list[str], labels: list[int]) -> dict[str, float]:
        robustness = evaluate_robustness(predict_fn, texts, labels)
        return {
            "clean_f1": robustness.clean_metrics.f1,
            "adversarial_f1": robustness.adversarial_metrics.f1,
            "degradation": robustness.degradation,
        }

    def run_bias_analysis(self, frame: pd.DataFrame, prediction_column: str) -> dict[str, Any]:
        analyzer = BiasAnalyzer()
        report = analyzer.evaluate_length_bias(frame["clean_text"].astype(str).tolist(), frame["label_id"].to_numpy(), frame[prediction_column].to_numpy())
        return {"metric_gap": report.metric_gap, "grouped_metrics": report.grouped_metrics.to_dict(orient="records")}

    def run_compression_analysis(self, model: Any, tokenizer: Any, sample_texts: list[str]) -> dict[str, float]:
        inputs = tokenizer(sample_texts[:1], return_tensors="pt", padding=True, truncation=True, max_length=self.config.transformer.max_length)
        comparison = compare_compression(model, {key: value for key, value in inputs.items()})
        return {
            "original_size_mb": comparison.original_size_mb,
            "compressed_size_mb": comparison.compressed_size_mb,
            "original_latency_ms": comparison.original_latency_ms,
            "compressed_latency_ms": comparison.compressed_latency_ms,
            "speedup": comparison.speedup,
        }

    def save_metrics(self, metrics: dict[str, Any], path: str | Path) -> None:
        ensure_dir(Path(path).parent)
        save_json(metrics, path)

    def run_end_to_end(self) -> dict[str, Any]:
        """Run preprocessing, baseline training, transformer training, and research analyses."""

        artifacts = self.preprocess()
        baseline_metrics = self.train_baselines(artifacts.train_frame, artifacts.test_frame)
        transformer_trainer = self.train_transformer(artifacts.train_frame, artifacts.validation_frame)
        results = {
            "baseline_metrics": baseline_metrics,
            "transformer_history": {
                "train_loss": transformer_trainer.history.train_loss,
                "val_loss": transformer_trainer.history.val_loss,
                "val_accuracy": transformer_trainer.history.val_accuracy,
                "val_f1": transformer_trainer.history.val_f1,
            },
        }
        ensure_dir("outputs/metrics")
        self.save_metrics(results, "outputs/metrics/research_summary.json")
        tracker = LocalExperimentTracker("runs")
        tracker.start_run("end_to_end_research")
        tracker.log_metrics({"baseline_models": len(baseline_metrics), "transformer_epochs": len(transformer_trainer.history.epochs)})
        return results
