from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TrainingWeightPlan:
    weights: np.ndarray
    eligible: np.ndarray
    ema_ranks: np.ndarray


def _average_percentile_ranks(values: np.ndarray) -> np.ndarray:
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a finite vector of losses")
    if not values.size:
        return np.empty(0, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    first = last - counts + 1
    return ((first + last) * 0.5 / values.size)[inverse]


def build_training_weight_plan(
    states: Mapping[int, Any],
    sample_ids: Sequence[int] | np.ndarray,
    *,
    observed_labels: Sequence[int] | np.ndarray,
    warmup_participations: int,
    ema_rank_threshold: float = 0.5,
    minimum_weight: float = 0.2,
    minimum_class_rank_samples: int = 20,
) -> TrainingWeightPlan:
    if warmup_participations < 0 or minimum_class_rank_samples < 2:
        raise ValueError("Invalid warmup or minimum class size")
    if not 0 <= ema_rank_threshold < 1 or not 0 < minimum_weight <= 1:
        raise ValueError("Invalid rank threshold or minimum weight")

    ids = np.asarray(sample_ids, dtype=np.int64)
    labels = np.asarray(observed_labels, dtype=np.int64)
    if ids.ndim != 1 or np.unique(ids).size != ids.size:
        raise ValueError("Expected unique sample IDs")
    if labels.shape != ids.shape or np.any(labels < 0):
        raise ValueError("Expected one nonnegative label per sample")

    losses = np.full(ids.size, np.nan)
    for i, sample_id in enumerate(ids):
        state = states.get(int(sample_id))
        if state is not None and state.participation > warmup_participations:
            if state.ema_loss is not None:
                losses[i] = state.ema_loss

    eligible = np.isfinite(losses)
    ranks = np.full(ids.size, np.nan)
    ranks[eligible] = _average_percentile_ranks(losses[eligible])
    for label in np.unique(labels[eligible]):
        group = eligible & (labels == label)
        if group.sum() >= minimum_class_rank_samples:
            ranks[group] = _average_percentile_ranks(losses[group])

    suspicion = np.zeros(ids.size)
    high = eligible & (ranks >= ema_rank_threshold)
    suspicion[high] = (ranks[high] - ema_rank_threshold) / (1.0 - ema_rank_threshold)
    weights = 1.0 - (1.0 - minimum_weight) * suspicion
    return TrainingWeightPlan(weights, eligible, ranks)
