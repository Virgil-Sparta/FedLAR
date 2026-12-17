from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import numpy as np

from .data import FederatedData, dirichlet_partition


REQUIRED = (
    "noisy_label_kv.txt", "noisy_train_key_list.txt",
    "clean_label_kv.txt", "clean_test_key_list.txt",
)


def resolve_clothing_root(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    candidates = [root, *(root / name for name in ("clothing1m", "Clothing1M", "clothing1M"))]
    unique = {os.path.normcase(str(p.resolve())): p for p in candidates}
    found = [p for p in unique.values() if all((p / name).is_file() for name in REQUIRED)]
    if len(found) != 1:
        raise FileNotFoundError(
            f"Expected one Clothing1M folder under {root}, containing {', '.join(REQUIRED)}. "
            "Extract both images and annotations, then pass --data-root to that folder."
        )
    return found[0]


def _key(value: str) -> str:
    value = value.strip().replace("\\", "/")
    parts = PurePosixPath(value)
    if not value or parts.is_absolute() or ".." in parts.parts or ":" in value:
        raise ValueError(f"Invalid relative image path in annotation: {value!r}")
    return parts.as_posix()


def _labels(path: Path) -> dict[str, int]:
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        try:
            name, raw = line.rsplit(maxsplit=1)
            name, label = _key(name), int(raw)
        except ValueError as exc:
            raise ValueError(f"Malformed annotation in {path}: {line!r}") from exc
        if not 0 <= label < 14 or name in result:
            raise ValueError(f"Duplicate path or label outside [0,13] in {path}: {line!r}")
        result[name] = label
    return result


def _keys(path: Path) -> list[str]:
    result = [_key(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not result or len(set(result)) != len(result):
        raise ValueError(f"Empty or duplicate image list: {path}")
    return result


def _balanced_subset(labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size <= 0 or size == len(labels):
        return np.arange(len(labels), dtype=np.int64)
    if size > len(labels):
        raise ValueError(f"Requested {size} training samples, but the list contains {len(labels)}")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    quotas = np.full(len(classes), size // len(classes), dtype=int)
    quotas[rng.permutation(len(classes))[: size % len(classes)]] += 1
    selected = []
    for label, quota in zip(classes, quotas):
        positions = np.flatnonzero(labels == label)
        if quota > len(positions):
            raise ValueError(
                f"Class {label} has only {len(positions)} samples; cannot draw a balanced subset "
                f"of {size}. Use a smaller --train-samples or 0 for the complete noisy split."
            )
        selected.extend(rng.choice(positions, size=int(quota), replace=False).tolist())
    return np.asarray(sorted(selected), dtype=np.int64)


def build_clothing_data(config: dict) -> FederatedData:
    if str(config["noise"]["type"]).lower() != "clothing1m":
        raise ValueError("Clothing1M must use its existing noisy labels, not synthetic noise")
    root = resolve_clothing_root(config["data"]["root"])
    noisy, clean = _labels(root / REQUIRED[0]), _labels(root / REQUIRED[2])
    train_keys, test_keys = _keys(root / REQUIRED[1]), _keys(root / REQUIRED[3])
    if set(train_keys).intersection(test_keys):
        raise ValueError("Noisy training and clean test lists overlap")
    try:
        labels = np.asarray([noisy[name] for name in train_keys], dtype=np.int64)
        test_labels = np.asarray([clean[name] for name in test_keys], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Image list has no corresponding label: {exc}") from exc
    requested = int(config["data"].get("train_samples", 64000))
    if requested < 0:
        raise ValueError("data.train_samples must be non-negative (0 means full noisy split)")
    selected = _balanced_subset(labels, requested, int(config["data"].get("sample_seed", 20261106)))
    chosen_keys = [train_keys[int(i)] for i in selected]
    labels = labels[selected]
    test_limit = config["data"].get("test_limit")
    if test_limit is not None:
        if int(test_limit) <= 0:
            raise ValueError("data.test_limit must be positive")
        test_keys = test_keys[: int(test_limit)]
        test_labels = test_labels[: int(test_limit)]
    paths = np.asarray([str(root / key) for key in chosen_keys], dtype=object)
    test_paths = np.asarray([str(root / key) for key in test_keys], dtype=object)
    missing = [p for p in [*paths, *test_paths] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files are missing, for example {missing[0]}")
    clients = dirichlet_partition(
        labels, int(config["partition"]["num_clients"]), float(config["partition"]["alpha"]),
        int(config["partition"]["min_size"]), int(config["seed"]),
    )
    annotation_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in REQUIRED}
    subset_hash = hashlib.sha256("\n".join(chosen_keys).encode("utf-8")).hexdigest()
    test_hash = hashlib.sha256("\n".join(test_keys).encode("utf-8")).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(
        [annotation_hashes, subset_hash, test_hash], sort_keys=True,
    ).encode("utf-8")).hexdigest()
    metadata = {
        "dataset": "Clothing1M", "root": str(root), "source_train_count": len(train_keys),
        "train_count": len(paths), "test_count": len(test_paths), "num_classes": 14,
        "sample_seed": int(config["data"].get("sample_seed", 20261106)),
        "subset_policy": "complete_noisy_split" if len(selected) == len(train_keys) else "fixed_observed_class_balanced",
        "subset_sha256": subset_hash, "test_sha256": test_hash,
        "annotation_sha256": annotation_hashes, "fingerprint": fingerprint,
        "partition_labels": "observed_noisy_labels", "fixed_client_assignments": True,
        "clean_train_used": False, "clean_validation_used": False,
        "complete_training_truth": False, "actual_noise_rate": None,
        "client_sizes": [len(ids) for ids in clients],
        "partition_sha256": hashlib.sha256(b"".join(ids.astype("<i8").tobytes() + b"|" for ids in clients)).hexdigest(),
        "source_indices": selected.tolist(),
    }
    expected = config["data"].get("fingerprint")
    if expected is not None and expected != fingerprint:
        raise ValueError("Clothing1M annotation/subset fingerprint changed; refusing to resume different data")
    return FederatedData(
        paths, test_paths, test_labels, labels, clients, 14, metadata,
    )
