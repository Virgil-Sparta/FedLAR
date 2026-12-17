from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .hc_lar import HCLARPlan


@dataclass(frozen=True)
class StoredAction:
    kind: str
    label: int
    remaining: int
    source_round: int
    votes: tuple[int, ...]


@dataclass(frozen=True)
class HCLARTrainingActionPlan:
    sample_ids: np.ndarray
    observed_weight_after: np.ndarray
    updates: tuple[StoredAction, ...]

    def observed_weight_mapping(self) -> dict[int, float]:
        return dict(zip(self.sample_ids.tolist(), self.observed_weight_after.tolist()))

def _confirmed_label(votes: tuple[int, ...], required: int) -> int:
    valid = [label for label in votes if label >= 0]
    if len(valid) < required:
        return -1
    labels, counts = np.unique(valid, return_counts=True)
    best = int(np.argmax(counts))
    return int(labels[best]) if counts[best] >= required else -1


def build_hc_lar_training_action(
    plan: HCLARPlan,
    *,
    base_weights: np.ndarray,
    states: Mapping[int, Any],
    num_classes: int,
    round_index: int,
    observed_labels: Sequence[int] | np.ndarray | None = None,
    lar2_evidence_start_round: int = 60,
    lar2_action_start_round: int = 80,
    lar2_window_size: int = 4,
    lar2_required_confirmations: int = 2,
    lar2_ambiguous_ttl_participations: int = 5,
    lar2_strict_ttl_participations: int = 5,
    lar2_ambiguous_observed_multiplier: float = 1.0,
    lar2_strict_observed_multiplier: float = 0.5,
    lar2_broad_min_semantic_confidence: float = 0.50,
    lar2_broad_min_history_lcb: float = 0.0,
    lar2_broad_min_ema_rank: float = 0.65,
    lar2_broad_min_persistence_count: int = 2,
    lar2_strict_min_semantic_confidence: float = 0.65,
    lar2_strict_min_history_lcb: float = 0.50,
    lar2_strict_min_ema_rank: float = 0.80,
    lar2_strict_min_persistence_count: int = 3,
) -> HCLARTrainingActionPlan:
    if not 1 <= lar2_evidence_start_round <= lar2_action_start_round:
        raise ValueError("Evidence collection must start no later than reweighting")
    if not 2 <= lar2_required_confirmations <= lar2_window_size:
        raise ValueError("Invalid number of confirmations")
    if not 1 <= lar2_ambiguous_ttl_participations <= lar2_strict_ttl_participations:
        raise ValueError("Invalid action lifetime")
    if not 0 <= lar2_strict_observed_multiplier <= lar2_ambiguous_observed_multiplier <= 1:
        raise ValueError("Invalid observed-label multipliers")
    if not 1 <= lar2_broad_min_persistence_count <= lar2_strict_min_persistence_count:
        raise ValueError("Invalid persistence counts")
    for threshold in (
        lar2_broad_min_ema_rank, lar2_strict_min_ema_rank,
        lar2_broad_min_semantic_confidence, lar2_strict_min_semantic_confidence,
    ):
        if not 0 <= threshold <= 1:
            raise ValueError("Confidence and rank thresholds must lie in [0, 1]")

    ids = np.asarray(plan.sample_ids, dtype=np.int64)
    size = ids.size
    if ids.ndim != 1 or num_classes < 2 or round_index < 0:
        raise ValueError("Invalid sample IDs, class count or round")
    if observed_labels is not None and np.shape(observed_labels) != ids.shape:
        raise ValueError("Observed labels must align with sample IDs")
    base = np.asarray(base_weights, dtype=np.float64)
    if base.shape != ids.shape or not np.isfinite(base).all() or np.any(base < 0):
        raise ValueError("Expected a finite nonnegative base weight per sample")

    current = int(round_index) + 1
    collect = current >= lar2_evidence_start_round
    apply = current >= lar2_action_start_round
    ranks = np.nan_to_num(plan.ema_ranks, nan=0.0, posinf=1.0, neginf=0.0)
    broad = (
        collect
        & plan.eligible
        & plan.directional_conflicts
        & (ranks >= lar2_broad_min_ema_rank)
        & (plan.semantic_confidences >= lar2_broad_min_semantic_confidence)
        & (plan.history_lcbs >= lar2_broad_min_history_lcb)
        & (plan.persistence_counts >= lar2_broad_min_persistence_count)
    )
    strict = (
        broad
        & plan.candidates
        & (ranks >= lar2_strict_min_ema_rank)
        & (plan.semantic_confidences >= lar2_strict_min_semantic_confidence)
        & (plan.history_lcbs >= lar2_strict_min_history_lcb)
        & (plan.persistence_counts >= lar2_strict_min_persistence_count)
    )

    weights = base.copy()
    updates = []
    for i, sample_id in enumerate(ids):
        state = states.get(int(sample_id))
        kind = getattr(state, "lar2_state", "none")
        label = int(getattr(state, "lar2_label", -1))
        remaining = max(0, int(getattr(state, "lar2_remaining", 0)))
        source = int(getattr(state, "lar2_source_round", -1))
        votes = tuple(getattr(state, "lar2_evidence_history", ()))[-lar2_window_size:]
        if kind not in ("none", "strict", "ambiguous"):
            raise ValueError(f"Invalid stored action for sample {sample_id}")
        active = kind != "none" and remaining > 0
        if active and apply:
            if source >= current:
                raise ValueError("Stored evidence must precede the current round")
            if kind == "strict" and not 0 <= label < num_classes:
                raise ValueError("Invalid stored alternative class")
            weights[i] *= (
                lar2_strict_observed_multiplier if kind == "strict"
                else lar2_ambiguous_observed_multiplier
            )

        if active:
            remaining -= 1
        if remaining == 0:
            kind, label, source = "none", -1, -1

        if collect:
            alternative = int(plan.alternative_labels[i])
            votes = (votes + (alternative if strict[i] else -1,))[-lar2_window_size:]
            confirmed = _confirmed_label(votes, lar2_required_confirmations)
            if confirmed >= 0:
                kind, label, source = "strict", confirmed, current
                remaining = lar2_strict_ttl_participations
            elif broad[i] and kind != "strict":
                kind, label, source = "ambiguous", alternative, current
                remaining = lar2_ambiguous_ttl_participations
        updates.append(StoredAction(kind, label, remaining, source, votes))

    return HCLARTrainingActionPlan(ids.copy(), weights, tuple(updates))


def commit_hc_lar_drop_bank(states: Mapping[int, Any], action: HCLARTrainingActionPlan) -> None:
    for sample_id, update in zip(action.sample_ids, action.updates):
        state = states[int(sample_id)]
        state.lar2_state = update.kind
        state.lar2_label = update.label
        state.lar2_remaining = update.remaining
        state.lar2_source_round = update.source_round
        state.lar2_evidence_history = list(update.votes)
