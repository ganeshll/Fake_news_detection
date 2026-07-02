"""Adversarial robustness testing for fake news classifiers."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

import numpy as np

from fake_news_detection.evaluation.metrics import ClassificationMetrics, compute_classification_metrics


def random_deletion(text: str, deletion_probability: float = 0.1) -> str:
    tokens = text.split()
    if len(tokens) <= 1:
        return text
    kept_tokens = [token for token in tokens if random.random() > deletion_probability]
    return " ".join(kept_tokens) if kept_tokens else random.choice(tokens)


def random_swap(text: str, swap_count: int = 1) -> str:
    tokens = text.split()
    if len(tokens) < 2:
        return text
    tokens = tokens[:]
    for _ in range(swap_count):
        first, second = random.sample(range(len(tokens)), 2)
        tokens[first], tokens[second] = tokens[second], tokens[first]
    return " ".join(tokens)


def character_noise(text: str, noise_probability: float = 0.05) -> str:
    noisy_chars: list[str] = []
    for character in text:
        if character.isalpha() and random.random() < noise_probability:
            noisy_chars.append(random.choice("abcdefghijklmnopqrstuvwxyz"))
        else:
            noisy_chars.append(character)
    return "".join(noisy_chars)


def perturb_texts(texts: list[str], method: str = "random_deletion", random_state: int = 42) -> list[str]:
    random.seed(random_state)
    perturbation_map = {
        "random_deletion": random_deletion,
        "random_swap": random_swap,
        "character_noise": character_noise,
    }
    perturb_fn = perturbation_map.get(method, random_deletion)
    return [perturb_fn(text) for text in texts]


@dataclass(slots=True)
class RobustnessResult:
    clean_metrics: ClassificationMetrics
    adversarial_metrics: ClassificationMetrics
    degradation: float


def evaluate_robustness(
    predict_fn: Callable[[list[str]], np.ndarray],
    texts: list[str],
    labels: list[int] | np.ndarray,
    method: str = "random_deletion",
) -> RobustnessResult:
    clean_predictions = np.asarray(predict_fn(texts))
    adversarial_texts = perturb_texts(texts, method=method)
    adversarial_predictions = np.asarray(predict_fn(adversarial_texts))
    labels_array = np.asarray(labels)
    clean_metrics = compute_classification_metrics(labels_array, clean_predictions)
    adversarial_metrics = compute_classification_metrics(labels_array, adversarial_predictions)
    degradation = clean_metrics.f1 - adversarial_metrics.f1
    return RobustnessResult(
        clean_metrics=clean_metrics,
        adversarial_metrics=adversarial_metrics,
        degradation=float(degradation),
    )
