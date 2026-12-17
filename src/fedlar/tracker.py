from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SampleState:
    participation: int = 0
    ema_loss: float | None = None
    semantic_ema: list[float] | None = None
    semantic_top_history: list[int] = field(default_factory=list)
    hc_lar_contrast_history: list[float] = field(default_factory=list)
    hc_lar_alternative_history: list[int] = field(default_factory=list)
    lar2_state: str = "none"
    lar2_remaining: int = 0
    lar2_label: int = -1
    lar2_source_round: int = -1
    lar2_evidence_history: list[int] = field(default_factory=list)


class SampleTracker:
    def __init__(self, ema_beta, warmup_participations, stability_window):
        self.ema_beta = ema_beta
        self.warmup = warmup_participations
        self.window = stability_window
        self.states = {}

    def update(self, measurement):
        beta = self.ema_beta
        probs = np.clip(np.asarray(measurement.probabilities, dtype=np.float64), 1e-8, 1.0)
        for index, raw, loss in zip(measurement.sample_ids, probs, measurement.losses):
            key = int(index)
            if key not in self.states:
                self.states[key] = SampleState()
            state = self.states[key]
            state.participation += 1
            loss = float(loss)
            if state.ema_loss is None:
                state.ema_loss = loss
            else:
                state.ema_loss = beta * state.ema_loss + (1 - beta) * loss
            if state.semantic_ema is None:
                semantic = raw.copy()
            else:
                semantic = beta * np.asarray(state.semantic_ema) + (1 - beta) * raw
            semantic /= semantic.sum()
            state.semantic_ema = semantic.tolist()
            state.semantic_top_history.append(int(np.argsort(semantic)[-1]))
            state.semantic_top_history = state.semantic_top_history[-self.window:]

    def state_dict(self):
        return {i: vars(state) for i, state in self.states.items()}

    def load_state_dict(self, records):
        self.states = {int(i): SampleState(**record) for i, record in records.items()}
