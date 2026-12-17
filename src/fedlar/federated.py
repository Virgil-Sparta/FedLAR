from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .runtime import autocast_context, make_grad_scaler


@dataclass(frozen=True)
class Measurement:
    sample_ids: np.ndarray
    labels: np.ndarray
    logits: np.ndarray
    probabilities: np.ndarray
    losses: np.ndarray


@dataclass(frozen=True)
class ContextCrossfitTraining:
    measurement: Measurement
    self_excluded: np.ndarray
    trusted_context: np.ndarray
    context_class_counts: np.ndarray


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def aggregate_models(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[int | float],
) -> dict[str, torch.Tensor]:
    if not state_dicts or len(state_dicts) != len(weights):
        raise ValueError("state_dicts and weights must be non-empty and aligned")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("Aggregation weights must sum to a positive value")
    keys = list(state_dicts[0].keys())
    if any(list(state.keys()) != keys for state in state_dicts[1:]):
        raise ValueError("All state dictionaries must have identical keys and order")
    largest = int(np.argmax(np.asarray(weights)))
    averaged: dict[str, torch.Tensor] = {}
    for key in keys:
        first = state_dicts[0][key]
        if first.is_floating_point() or first.is_complex():
            accumulator = torch.zeros_like(first, dtype=torch.float64)
            for state, weight in zip(state_dicts, weights):
                accumulator.add_(state[key].to(dtype=torch.float64), alpha=float(weight) / total)
            averaged[key] = accumulator.to(dtype=first.dtype)
        else:
            averaged[key] = state_dicts[largest][key].clone()
    return averaged


def make_loader(
    dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        generator=generator,
        drop_last=False,
    )


def _inputs(inputs, device, channels_last):
    inputs = inputs.to(device, non_blocking=True)
    if channels_last:
        return inputs.contiguous(memory_format=torch.channels_last)
    return inputs


def _optimizer(model, config):
    return torch.optim.SGD(
        model.parameters(),
        lr=float(config["lr"]),
        momentum=float(config.get("momentum", 0.0)),
        weight_decay=float(config.get("weight_decay", 0.0)),
    )


@torch.no_grad()
def measure_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    channels_last: bool,
) -> Measurement:
    model.eval()
    all_ids: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_logits: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_losses: list[np.ndarray] = []
    for inputs, labels, sample_ids in loader:
        inputs = _inputs(inputs, device, channels_last)
        labels_device = labels.to(device, non_blocking=True)
        logits = model(inputs.float()).float()
        probabilities = torch.softmax(logits, dim=1)
        losses = F.cross_entropy(logits, labels_device, reduction="none")
        all_ids.append(sample_ids.numpy())
        all_labels.append(labels.numpy())
        all_logits.append(logits.cpu().numpy())
        all_probs.append(probabilities.cpu().numpy())
        all_losses.append(losses.cpu().numpy())
    return Measurement(
        sample_ids=np.concatenate(all_ids),
        labels=np.concatenate(all_labels),
        logits=np.concatenate(all_logits),
        probabilities=np.concatenate(all_probs),
        losses=np.concatenate(all_losses),
    )


def train_local(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    optimizer_config: dict[str, Any],
    amp: bool,
    channels_last: bool,
    sample_weights: Mapping[int, float],
) -> float:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not sample_weights or any(not np.isfinite(w) or w <= 0 for w in sample_weights.values()):
        raise ValueError("FedLAR requires finite, positive sample weights")

    model.train()
    optimizer = _optimizer(model, optimizer_config)
    scaler = make_grad_scaler(amp)
    total_weight = weighted_sum = 0.0
    for _ in range(epochs):
        for inputs, labels, sample_ids in loader:
            inputs = _inputs(inputs, device, channels_last)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(amp):
                logits = model(inputs)
                ce = F.cross_entropy(logits, labels, reduction="none")
                weights = torch.as_tensor(
                    [sample_weights[i] for i in sample_ids.tolist()],
                    device=device,
                    dtype=torch.float32,
                )
                weight_sum = torch.sum(weights)
                batch_sum = torch.sum(ce.float() * weights)
                loss = batch_sum / weight_sum.clamp_min(1e-12)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            weighted_sum += float(batch_sum.detach().cpu())
            total_weight += float(weight_sum.cpu())
    return weighted_sum / max(total_weight, 1e-12)


def make_stratified_context_folds(
    sample_ids: Sequence[int] | np.ndarray,
    observed_labels: Sequence[int] | np.ndarray,
    *,
    seed: int,
    num_folds: int = 2,
) -> np.ndarray:
    if num_folds != 2:
        raise ValueError("Context-LAR requires two folds")
    ids = np.asarray(sample_ids, dtype=np.int64)
    labels = np.asarray(observed_labels, dtype=np.int64)
    if ids.ndim != 1 or labels.shape != ids.shape:
        raise ValueError("sample_ids and observed_labels must be aligned one-dimensional arrays")
    if len(ids) < 2:
        raise ValueError("At least two client samples are required for two-fold context-LAR")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("sample_ids must be unique within a client")

    folds = np.full(len(ids), -1, dtype=np.int8)

    def digest(value: str) -> int:
        encoded = value.encode("utf-8")
        return int.from_bytes(hashlib.blake2b(encoded, digest_size=8).digest(), "little")

    for label in np.unique(labels):
        positions = np.flatnonzero(labels == label)
        ordered = sorted(
            positions.tolist(),
            key=lambda position: digest(f"{int(seed)}|{int(label)}|{int(ids[position])}"),
        )
        offset = digest(f"{int(seed)}|class|{int(label)}") % num_folds
        for rank, position in enumerate(ordered):
            folds[position] = int((rank + offset) % num_folds)

    if np.any(folds < 0):
        raise AssertionError("Context fold assignment left samples unassigned")
    for missing_fold in range(num_folds):
        if np.any(folds == missing_fold):
            continue
        donor_fold = 1 - missing_fold
        donor_positions = np.flatnonzero(folds == donor_fold)
        chosen = min(
            donor_positions.tolist(),
            key=lambda position: digest(f"{int(seed)}|fallback|{int(ids[position])}"),
        )
        folds[chosen] = missing_fold
    return folds


def _combine_measurements(
    parts: Sequence[Measurement],
    expected_sample_ids: np.ndarray,
) -> Measurement:
    if not parts:
        raise ValueError("At least one measurement part is required")
    ids = np.concatenate([part.sample_ids for part in parts])
    if len(np.unique(ids)) != len(ids):
        raise AssertionError("Cross-fit target measurements contain duplicate sample ids")
    expected = np.asarray(expected_sample_ids, dtype=np.int64)
    if set(ids.tolist()) != set(expected.tolist()):
        raise AssertionError("Cross-fit target measurements do not cover the client exactly once")
    positions = {int(sample_id): index for index, sample_id in enumerate(ids)}
    order = np.asarray([positions[int(sample_id)] for sample_id in expected], dtype=np.int64)
    labels = np.concatenate([part.labels for part in parts])[order]
    logits = np.concatenate([part.logits for part in parts])[order]
    probabilities = np.concatenate([part.probabilities for part in parts])[order]
    losses = np.concatenate([part.losses for part in parts])[order]
    return Measurement(expected.copy(), labels, logits, probabilities, losses)


def _balanced_context(positions, labels, seed):
    generator = np.random.default_rng(seed)
    classes = np.unique(labels[positions])
    per_class = int(np.ceil(len(positions) / len(classes)))
    balanced = []
    for label in classes:
        candidates = positions[labels[positions] == label]
        chosen = generator.choice(candidates, size=per_class, replace=len(candidates) < per_class)
        balanced.extend(chosen.tolist())
    generator.shuffle(balanced)
    return balanced


def _probe(model, train_loader, target_loader, config, device, amp, channels_last):
    optimizer = _optimizer(model, config)
    scaler = make_grad_scaler(amp)
    model.train()
    for inputs, labels, _ in train_loader:
        inputs = _inputs(inputs, device, channels_last)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(amp):
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    return measure_model(model, target_loader, device, channels_last)


def train_two_fold_context_probes(
    *,
    model_factory,
    global_state: Mapping[str, torch.Tensor],
    train_dataset,
    measure_dataset,
    device: torch.device,
    optimizer_config: dict[str, Any],
    train_batch_size: int,
    measure_batch_size: int,
    num_workers: int,
    seed: int,
    amp: bool,
    channels_last: bool,
    context_sample_mask: np.ndarray,
    balance_context_classes: bool = False,
    minimum_context_samples: int = 1,
    fallback_to_all_context: bool = True,
    num_classes: int | None = None,
) -> ContextCrossfitTraining:
    ids = np.asarray(measure_dataset.sample_ids, dtype=np.int64)
    labels = np.asarray(measure_dataset.labels, dtype=np.int64)
    train_ids = np.asarray(train_dataset.sample_ids, dtype=np.int64)
    if not np.array_equal(train_ids, ids):
        raise ValueError("Train and deterministic measurement datasets must be aligned")
    target_folds = make_stratified_context_folds(ids, labels, seed=seed, num_folds=2)
    requested_context = np.asarray(context_sample_mask, dtype=bool)
    if requested_context.shape != (len(ids),):
        raise ValueError("context_sample_mask must align with the client dataset")
    if int(minimum_context_samples) < 1:
        raise ValueError("minimum_context_samples must be positive")
    measurement_parts = []
    trusted_by_target = np.zeros(len(ids), dtype=bool)
    class_dimension = int(num_classes) if num_classes is not None else int(np.max(labels)) + 1
    if class_dimension <= int(np.max(labels)) or np.min(labels) < 0:
        raise ValueError("num_classes does not cover the observed labels")
    class_counts_by_target = np.zeros((len(ids), class_dimension), dtype=np.int32)

    for target_fold in (0, 1):
        targets = np.flatnonzero(target_folds == target_fold)
        opposite = np.flatnonzero(target_folds != target_fold)
        context = opposite[requested_context[opposite]]
        trusted = len(context) >= minimum_context_samples
        if not trusted and fallback_to_all_context:
            context = opposite
        if not len(targets) or not len(context):
            raise ValueError("Context and target sets must both be nonempty")
        if np.intersect1d(ids[context], ids[targets], assume_unique=True).size:
            raise AssertionError("The context contains a target sample")
        trusted_by_target[targets] = trusted
        class_counts_by_target[targets] = np.bincount(labels[context], minlength=class_dimension)

        loader_positions = context.tolist()
        if balance_context_classes:
            loader_positions = _balanced_context(context, labels, int(seed) + 307 * (target_fold + 1))
        train_loader = make_loader(
            Subset(train_dataset, loader_positions),
            train_batch_size,
            True,
            num_workers,
            int(seed) + 101 * (target_fold + 1),
            device.type == "cuda",
        )
        target_loader = make_loader(
            Subset(measure_dataset, targets.tolist()),
            measure_batch_size,
            False,
            num_workers,
            int(seed) + 211 * (target_fold + 1),
            device.type == "cuda",
        )
        probe_model = clone_model_with_state(model_factory, global_state, device)
        if channels_last:
            probe_model = probe_model.to(memory_format=torch.channels_last)
        measurement_parts.append(_probe(
            probe_model, train_loader, target_loader, optimizer_config, device, amp, channels_last,
        ))
        del probe_model, train_loader, target_loader

    return ContextCrossfitTraining(
        measurement=_combine_measurements(measurement_parts, ids),
        self_excluded=np.ones(len(ids), dtype=bool),
        trusted_context=trusted_by_target,
        context_class_counts=class_counts_by_target,
    )


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    channels_last: bool,
) -> dict[str, float]:
    model.eval()
    correct = total = 0
    for inputs, labels, _ in loader:
        logits = model(_inputs(inputs, device, channels_last).float())
        correct += int((logits.argmax(dim=1).cpu() == labels).sum())
        total += len(labels)
    if not total:
        raise ValueError("Empty evaluation set")
    return {"accuracy": correct / total}


def clone_model_with_state(model_factory, state: Mapping[str, torch.Tensor], device: torch.device):
    model = model_factory().to(device)
    model.load_state_dict(copy.deepcopy(state), strict=True)
    return model
