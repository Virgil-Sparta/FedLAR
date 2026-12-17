from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .reweighting import TrainingWeightPlan


EPSILON = 1e-8


def observed_log_odds_margin_numpy(
    logits: np.ndarray,
    observed_labels: Sequence[int] | np.ndarray,
) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(observed_labels, dtype=np.int64)
    if values.ndim != 2 or labels.shape != (len(values),):
        raise ValueError("logits and observed_labels must be aligned")
    if values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("logits must be finite and contain at least two classes")
    if np.any(labels < 0) or np.any(labels >= values.shape[1]):
        raise ValueError("observed_labels contain an invalid class")
    observed = values[np.arange(len(values)), labels]
    competitors = values.copy()
    competitors[np.arange(len(values)), labels] = -np.inf
    maximum = np.max(competitors, axis=1)
    logsumexp = maximum + np.log(
        np.sum(np.exp(competitors - maximum[:, None]), axis=1)
    )
    return observed - logsumexp


def trusted_context_mask(
    weight_plan: TrainingWeightPlan,
    *,
    maximum_ema_rank: float,
) -> np.ndarray:
    threshold = float(maximum_ema_rank)
    if not 0.0 < threshold <= 1.0:
        raise ValueError("maximum_ema_rank must be in (0, 1]")
    ranks = np.asarray(weight_plan.ema_ranks, dtype=np.float64)
    eligible = np.asarray(weight_plan.eligible, dtype=bool)
    if ranks.shape != eligible.shape:
        raise ValueError("EMA ranks and eligibility must be aligned")
    return eligible & np.isfinite(ranks) & (ranks <= threshold)


def _semantic_with_current_pre(
    state: Any | None,
    current: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, list[int]]:
    probabilities = np.asarray(current, dtype=np.float64)
    previous = getattr(state, "semantic_ema", None) if state is not None else None
    if previous is None:
        semantic = probabilities.copy()
    else:
        semantic = float(beta) * np.asarray(previous, dtype=np.float64) + (
            1.0 - float(beta)
        ) * probabilities
    semantic = np.clip(semantic, EPSILON, None)
    semantic /= semantic.sum()
    history = list(getattr(state, "semantic_top_history", []) or [])
    history.append(int(np.argmax(semantic)))
    return semantic, history


def _robust_z(values: np.ndarray) -> np.ndarray:
    data = np.asarray(values, dtype=np.float64)
    if data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("Robust normalization expects finite one-dimensional data")
    if not len(data):
        return data.copy()
    median = float(np.median(data))
    mad = float(np.median(np.abs(data - median)))
    scale = 1.4826 * mad
    if scale <= EPSILON:
        scale = float(np.std(data))
    if scale <= EPSILON:
        return np.zeros(len(data), dtype=np.float64)
    return np.clip((data - median) / scale, -8.0, 8.0)


def _classwise_robust_z(
    values: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    minimum_class_samples: int,
) -> np.ndarray:
    result = np.full(len(values), np.nan, dtype=np.float64)
    positions = np.flatnonzero(valid)
    if len(positions) < 2:
        return result
    result[positions] = _robust_z(values[positions])
    for label in np.unique(labels[positions]):
        class_positions = positions[labels[positions] == int(label)]
        if len(class_positions) >= int(minimum_class_samples):
            result[class_positions] = _robust_z(values[class_positions])
    return result


@dataclass(frozen=True)
class HCLARPlan:
    sample_ids: np.ndarray
    alternative_labels: np.ndarray
    semantic_confidences: np.ndarray
    contrast_z: np.ndarray
    directional_conflicts: np.ndarray
    history_lcbs: np.ndarray
    persistence_counts: np.ndarray
    ema_ranks: np.ndarray
    eligible: np.ndarray
    candidates: np.ndarray
    history_window: int

def build_hc_lar_plan(
    states: Mapping[int, Any],
    *,
    sample_ids: Sequence[int] | np.ndarray,
    observed_labels: Sequence[int] | np.ndarray,
    pre_probabilities: np.ndarray,
    pre_logits: np.ndarray,
    context_logits: np.ndarray,
    context_self_excluded: Sequence[bool] | np.ndarray,
    context_trusted: Sequence[bool] | np.ndarray,
    context_class_counts: np.ndarray,
    ema_ranks: Sequence[float] | np.ndarray,
    ema_beta: float = 0.8,
    minimum_participations: int = 10,
    semantic_window: int = 3,
    minimum_semantic_margin: float = 0.20,
    history_window: int = 5,
    persistence_required: int = 3,
    contrast_z_threshold: float = 0.50,
    uncertainty_lambda: float = 1.0,
    ema_suspicion_threshold: float = 0.60,
    minimum_class_rank_samples: int = 20,
    minimum_trusted_per_class: int = 5,
) -> HCLARPlan:
    ids = np.asarray(sample_ids, dtype=np.int64)
    labels = np.asarray(observed_labels, dtype=np.int64)
    pre_probs = np.asarray(pre_probabilities, dtype=np.float64)
    logits_pre = np.asarray(pre_logits, dtype=np.float64)
    logits_context = np.asarray(context_logits, dtype=np.float64)
    excluded = np.asarray(context_self_excluded, dtype=bool)
    trusted = np.asarray(context_trusted, dtype=bool)
    class_counts = np.asarray(context_class_counts, dtype=np.int64)
    ranks = np.asarray(ema_ranks, dtype=np.float64)
    size = len(ids)
    if labels.shape != (size,) or ranks.shape != (size,):
        raise ValueError("HC-LAR labels/ranks must align with sample_ids")
    if (
        pre_probs.ndim != 2
        or pre_probs.shape != logits_pre.shape
        or logits_pre.shape != logits_context.shape
    ):
        raise ValueError("HC-LAR pre/context predictions must have identical shapes")
    if pre_probs.shape[0] != size or pre_probs.shape[1] < 2:
        raise ValueError("HC-LAR predictions have an invalid shape")
    if excluded.shape != (size,) or trusted.shape != (size,):
        raise ValueError("HC-LAR context flags must align with sample_ids")
    if np.any(labels < 0) or np.any(labels >= pre_probs.shape[1]):
        raise ValueError("Observed labels must be valid class indices")
    if class_counts.shape != (size, pre_probs.shape[1]):
        raise ValueError("context_class_counts must be [samples, classes]")
    history_window = int(history_window)
    if history_window < 2:
        raise ValueError("history_window must be at least two")
    if not 1 <= int(persistence_required) <= int(history_window):
        raise ValueError("persistence_required must be within history_window")
    if int(semantic_window) < 2:
        raise ValueError("semantic_window must be at least two")

    alternatives = np.full(size, -1, dtype=np.int64)
    semantic_confidences = np.full(size, np.nan, dtype=np.float64)
    stable_alternatives = np.zeros(size, dtype=bool)
    for position, sample_id in enumerate(ids):
        state = states.get(int(sample_id))
        semantic, top_history = _semantic_with_current_pre(
            state,
            pre_probs[position],
            float(ema_beta),
        )
        order = np.argsort(semantic)
        alternative = int(order[-1])
        alternatives[position] = alternative
        semantic_confidences[position] = float(semantic[alternative])
        margin = float(semantic[order[-1]] - semantic[order[-2]])
        recent = top_history[-int(semantic_window) :]
        stable_alternatives[position] = bool(
            alternative != int(labels[position])
            and len(recent) == int(semantic_window)
            and len(set(int(value) for value in recent)) == 1
            and int(recent[-1]) == alternative
            and margin >= float(minimum_semantic_margin)
        )

    observed_support = class_counts[np.arange(size), labels]
    alternative_support = class_counts[np.arange(size), alternatives]
    pre_observed = observed_log_odds_margin_numpy(logits_pre, labels)
    context_observed = observed_log_odds_margin_numpy(logits_context, labels)
    pre_alternative = observed_log_odds_margin_numpy(logits_pre, alternatives)
    context_alternative = observed_log_odds_margin_numpy(logits_context, alternatives)
    delta_observed = context_observed - pre_observed
    delta_alternative = context_alternative - pre_alternative
    contrasts = delta_alternative - delta_observed
    context_valid = (
        excluded
        & trusted
        & stable_alternatives
        & (observed_support >= int(minimum_trusted_per_class))
        & (alternative_support >= int(minimum_trusted_per_class))
        & np.isfinite(contrasts)
    )
    contrast_z = _classwise_robust_z(
        contrasts,
        labels,
        context_valid,
        int(minimum_class_rank_samples),
    )
    directional = context_valid & (delta_observed < 0.0) & (delta_alternative > 0.0)

    history_lcbs = np.full(size, np.nan, dtype=np.float64)
    persistence_counts = np.zeros(size, dtype=np.int32)
    eligible = np.zeros(size, dtype=bool)
    candidates = np.zeros(size, dtype=bool)

    for position, sample_id in enumerate(ids):
        state = states.get(int(sample_id))
        values = list(getattr(state, "hc_lar_contrast_history", []) or [])
        alternative_history = list(getattr(state, "hc_lar_alternative_history", []) or [])
        if context_valid[position] and np.isfinite(contrast_z[position]):
            values.append(float(contrast_z[position]))
            alternative_history.append(int(alternatives[position]))
        values = values[-history_window:]
        alternative_history = alternative_history[-history_window:]
        if values:
            array = np.asarray(values, dtype=np.float64)
            median = float(np.median(array))
            mad = float(np.median(np.abs(array - median)))
            lcb = median - float(uncertainty_lambda) * (
                1.4826 * mad / np.sqrt(len(array))
            )
            history_lcbs[position] = lcb
            persistence_counts[position] = int(
                np.sum(array >= float(contrast_z_threshold))
            )

        participation = int(getattr(state, "participation", 0)) + 1
        recent_alternatives = alternative_history[-int(semantic_window) :]
        alternative_consistent = bool(
            len(recent_alternatives) == int(semantic_window)
            and len(set(int(value) for value in recent_alternatives)) == 1
            and int(recent_alternatives[-1]) == int(alternatives[position])
        )
        history_ready = len(values) >= history_window
        ema_high = bool(
            np.isfinite(ranks[position])
            and ranks[position] >= float(ema_suspicion_threshold)
        )
        eligible[position] = bool(
            context_valid[position]
            and participation >= int(minimum_participations)
            and history_ready
            and alternative_consistent
            and ema_high
        )
        candidates[position] = bool(
            eligible[position]
            and directional[position]
            and persistence_counts[position] >= int(persistence_required)
            and history_lcbs[position] >= float(contrast_z_threshold)
        )

    return HCLARPlan(
        sample_ids=ids.copy(),
        alternative_labels=alternatives,
        semantic_confidences=semantic_confidences,
        contrast_z=contrast_z,
        directional_conflicts=directional,
        history_lcbs=history_lcbs,
        persistence_counts=persistence_counts,
        ema_ranks=ranks.copy(),
        eligible=eligible,
        candidates=candidates,
        history_window=int(history_window),
    )


def commit_hc_lar_history(
    states: Mapping[int, Any],
    plan: HCLARPlan,
) -> None:
    for position, sample_id in enumerate(plan.sample_ids):
        value = float(plan.contrast_z[position])
        if not np.isfinite(value):
            continue
        state = states.get(int(sample_id))
        if state is None:
            raise KeyError(f"Tracker state missing after update for sample {sample_id}")
        values = list(getattr(state, "hc_lar_contrast_history", []) or [])
        alternatives = list(
            getattr(state, "hc_lar_alternative_history", []) or []
        )
        values.append(value)
        alternatives.append(int(plan.alternative_labels[position]))
        state.hc_lar_contrast_history = values[-plan.history_window :]
        state.hc_lar_alternative_history = alternatives[-plan.history_window :]
