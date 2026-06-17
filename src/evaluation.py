"""Evaluation helpers for rating prediction."""

import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np


@dataclass
class TimerResult:
    elapsed_seconds: float = 0.0


@contextmanager
def measure_time() -> TimerResult:
    """Measure elapsed wall-clock time for a code block."""
    result = TimerResult()
    start = time.perf_counter()
    try:
        yield result
    finally:
        result.elapsed_seconds = time.perf_counter() - start


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean squared error."""
    errors = y_true - y_pred
    return float(np.sqrt(np.mean(errors * errors)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return common prediction quality metrics."""
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }

