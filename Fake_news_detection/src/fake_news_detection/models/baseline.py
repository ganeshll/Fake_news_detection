"""Classical TF-IDF baseline models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from fake_news_detection.config import BaselineConfig
from fake_news_detection.evaluation.metrics import ClassificationMetrics, compute_classification_metrics


@dataclass(slots=True)
class BaselineBundle:
    """Container for a trained baseline model and vectorizer."""

    name: str
    pipeline: Pipeline


def build_tfidf_vectorizer(config: BaselineConfig | None = None) -> TfidfVectorizer:
    config = config or BaselineConfig()
    return TfidfVectorizer(
        max_features=config.max_features,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        stop_words="english",
        strip_accents="unicode",
        sublinear_tf=True,
    )


def build_baseline_models(config: BaselineConfig | None = None) -> dict[str, Pipeline]:
    vectorizer = build_tfidf_vectorizer(config)
    logistic = Pipeline(
        [
            ("tfidf", vectorizer),
            (
                "classifier",
                LogisticRegression(max_iter=2000, class_weight="balanced", n_jobs=None),
            ),
        ]
    )
    naive_bayes = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(config)),
            ("classifier", MultinomialNB(alpha=0.3)),
        ]
    )
    svm = Pipeline(
        [
            ("tfidf", build_tfidf_vectorizer(config)),
            (
                "classifier",
                CalibratedClassifierCV(
                    estimator=LinearSVC(class_weight="balanced"),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )
    return {"logistic_regression": logistic, "naive_bayes": naive_bayes, "svm": svm}


def train_baseline_models(
    x_train: list[str] | np.ndarray,
    y_train: list[int] | np.ndarray,
    config: BaselineConfig | None = None,
) -> dict[str, BaselineBundle]:
    """Train all TF-IDF baselines and return their fitted pipelines."""

    trained_models: dict[str, BaselineBundle] = {}
    for name, pipeline in build_baseline_models(config).items():
        trained_pipeline = pipeline.fit(x_train, y_train)
        trained_models[name] = BaselineBundle(name=name, pipeline=trained_pipeline)
    return trained_models


def _extract_scores(model: Pipeline, x_values: list[str] | np.ndarray) -> np.ndarray:
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "predict_proba"):
        scores = classifier.predict_proba(model.named_steps["tfidf"].transform(x_values))
        return scores[:, 1] if scores.ndim > 1 and scores.shape[1] > 1 else scores.ravel()
    if hasattr(classifier, "decision_function"):
        scores = classifier.decision_function(model.named_steps["tfidf"].transform(x_values))
        return np.asarray(scores)
    return np.asarray(model.predict(x_values))


def evaluate_baseline_model(
    bundle: BaselineBundle,
    x_test: list[str] | np.ndarray,
    y_test: list[int] | np.ndarray,
) -> tuple[ClassificationMetrics, np.ndarray, np.ndarray]:
    predictions = bundle.pipeline.predict(x_test)
    scores = _extract_scores(bundle.pipeline, x_test)
    metrics = compute_classification_metrics(np.asarray(y_test), np.asarray(predictions), np.asarray(scores))
    return metrics, np.asarray(predictions), np.asarray(scores)


def save_baseline_bundle(bundle: BaselineBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_baseline_bundle(path: str | Path) -> BaselineBundle:
    return joblib.load(path)
