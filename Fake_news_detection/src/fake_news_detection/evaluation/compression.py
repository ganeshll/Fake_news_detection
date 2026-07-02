"""Model compression and efficiency comparison."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass(slots=True)
class CompressionComparison:
    original_size_mb: float
    compressed_size_mb: float
    original_latency_ms: float
    compressed_latency_ms: float
    speedup: float


def count_parameters(model: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def estimate_model_size_mb(model: torch.nn.Module) -> float:
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    return float((parameter_bytes + buffer_bytes) / (1024 * 1024))


def dynamic_quantize_model(model: torch.nn.Module) -> torch.nn.Module:
    """Apply dynamic quantization to supported linear layers on CPU."""

    model_cpu = copy.deepcopy(model).cpu().eval()
    return torch.quantization.quantize_dynamic(model_cpu, {torch.nn.Linear}, dtype=torch.qint8)


def benchmark_model(model: torch.nn.Module, inputs: dict[str, torch.Tensor], repeats: int = 10) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(**inputs)
        start = time.perf_counter()
        for _ in range(repeats):
            model(**inputs)
        end = time.perf_counter()
    return float(((end - start) / repeats) * 1000.0)


def compare_compression(
    model: torch.nn.Module,
    inputs: dict[str, torch.Tensor],
    repeats: int = 10,
) -> CompressionComparison:
    compressed_model = dynamic_quantize_model(model)
    original_size = estimate_model_size_mb(model)
    compressed_size = estimate_model_size_mb(compressed_model)
    original_device = next(model.parameters()).device
    original_inputs = {key: value.to(original_device) for key, value in inputs.items()}
    original_latency = benchmark_model(model.to(original_device), original_inputs, repeats=repeats)
    compressed_latency = benchmark_model(compressed_model, {key: value.cpu() for key, value in inputs.items()}, repeats=repeats)
    speedup = original_latency / compressed_latency if compressed_latency > 0 else np.inf
    return CompressionComparison(
        original_size_mb=original_size,
        compressed_size_mb=compressed_size,
        original_latency_ms=original_latency,
        compressed_latency_ms=compressed_latency,
        speedup=float(speedup),
    )
