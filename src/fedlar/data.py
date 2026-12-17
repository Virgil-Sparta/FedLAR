from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class FederatedData:
    train_images: np.ndarray
    test_images: np.ndarray
    test_labels: np.ndarray
    observed_train_labels: np.ndarray
    client_indices: list[np.ndarray]
    num_classes: int
    metadata: dict = field(default_factory=dict)


def dataset_num_classes(name: str) -> int:
    sizes = {"cifar10": 10, "cifar100": 100, "clothing1m": 14}
    key = name.lower().replace("-", "")
    if key not in sizes:
        raise ValueError(f"Unsupported dataset: {name}")
    return sizes[key]


def resolve_cifar_root(root: str | Path, normalized_name: str) -> Path:
    base = Path(root)
    folder = "cifar-10-batches-py" if normalized_name == "cifar10" else "cifar-100-python"
    if base.name.lower().replace("-", "") == normalized_name or (base / folder).exists():
        return base
    return base / normalized_name


def load_cifar_arrays(
    root: str | Path,
    name: str,
    download: bool = True,
    limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from torchvision.datasets import CIFAR10, CIFAR100

    key = name.lower().replace("-", "")
    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100}.get(key)
    if cls is None:
        raise ValueError(f"Unsupported dataset: {name}")
    folder = resolve_cifar_root(root, key)
    try:
        train = cls(root=str(folder), train=True, download=download)
        test = cls(root=str(folder), train=False, download=download)
    except RuntimeError as exc:
        raise RuntimeError(f"Cannot load {name} under {folder}: {exc}") from exc
    end = None if limit is None else int(limit)
    return (
        np.asarray(train.data)[:end],
        np.asarray(train.targets, dtype=np.int64)[:end],
        np.asarray(test.data),
        np.asarray(test.targets, dtype=np.int64),
    )


def dirichlet_partition(
    labels: Sequence[int] | np.ndarray,
    num_clients: int,
    alpha: float,
    min_size: int,
    seed: int,
    max_attempts: int = 10_000,
) -> list[np.ndarray]:
    labels_array = np.asarray(labels, dtype=np.int64)
    if num_clients < 1:
        raise ValueError("num_clients must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if len(labels_array) < num_clients * min_size:
        raise ValueError("Dataset is too small for the requested minimum client size")

    classes = np.unique(labels_array)
    rng = np.random.default_rng(seed)
    for _ in range(max_attempts):
        buckets: list[list[int]] = [[] for _ in range(num_clients)]
        for class_id in classes:
            class_indices = np.flatnonzero(labels_array == class_id)
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
            average = len(labels_array) / num_clients
            capacity = np.asarray([len(bucket) < average for bucket in buckets], dtype=np.float64)
            adjusted = proportions * capacity
            if adjusted.sum() > 0:
                proportions = adjusted / adjusted.sum()
            boundaries = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            for client_id, split in enumerate(np.split(class_indices, boundaries)):
                buckets[client_id].extend(int(index) for index in split)
        if min(map(len, buckets)) >= min_size:
            result = []
            for bucket in buckets:
                array = np.asarray(bucket, dtype=np.int64)
                rng.shuffle(array)
                result.append(array)
            _validate_partition(result, len(labels_array))
            return result
    raise RuntimeError(
        f"Could not construct a Dirichlet partition with min_size={min_size} "
        f"after {max_attempts} attempts"
    )


def _validate_partition(partitions: Sequence[np.ndarray], total_size: int) -> None:
    merged = np.concatenate(partitions) if partitions else np.empty(0, dtype=np.int64)
    if len(merged) != total_size:
        raise AssertionError("Partition does not cover every sample exactly once")
    if len(np.unique(merged)) != total_size:
        raise AssertionError("Partition contains duplicate sample indices")
    if merged.min(initial=0) < 0 or merged.max(initial=-1) >= total_size:
        raise AssertionError("Partition contains out-of-range indices")


def inject_client_noise(
    true_labels: Sequence[int] | np.ndarray,
    client_indices: Sequence[np.ndarray],
    noise_type: str,
    rate: float,
    num_classes: int,
    seed: int,
) -> np.ndarray:
    labels = np.asarray(true_labels, dtype=np.int64)
    observed = labels.copy()
    mask = np.zeros(len(labels), dtype=bool)
    if not 0 <= rate < 1:
        raise ValueError("rate must be in [0, 1)")
    if noise_type not in {"symmetric", "pairflip", "none"}:
        raise ValueError(f"Unsupported noise type: {noise_type}")
    if noise_type == "none" or rate == 0:
        return observed

    master = np.random.SeedSequence(seed)
    child_sequences = master.spawn(len(client_indices))
    for indices, sequence in zip(client_indices, child_sequences):
        rng = np.random.default_rng(sequence)
        count = int(round(rate * len(indices)))
        if count == 0:
            continue
        selected = rng.choice(np.asarray(indices), size=count, replace=False)
        original = labels[selected]
        if noise_type == "pairflip":
            corrupted = (original + 1) % num_classes
        else:
            offsets = rng.integers(1, num_classes, size=count)
            corrupted = (original + offsets) % num_classes
        observed[selected] = corrupted
        mask[selected] = True
    if np.any(observed[mask] == labels[mask]):
        raise AssertionError("Noise injection left selected labels unchanged")
    return observed


def _human_labels(path, field, true_labels, classes):
    import torch

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Missing official CIFAR-{classes}N annotations: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not {"clean_label", field} <= payload.keys():
        raise ValueError(f"Expected clean_label and {field} in {source}")
    truth = np.asarray(true_labels, dtype=np.int64)
    clean, observed = (np.asarray(payload[key]) for key in ("clean_label", field))
    for values in (clean, observed):
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Expected one-dimensional integer annotations")
        if np.any((values < 0) | (values >= classes)):
            raise ValueError(f"Labels outside [0, {classes - 1}] in {source}")
    if len(clean) != len(observed) or not np.array_equal(clean[:len(truth)], truth):
        raise ValueError(f"CIFAR-{classes}N labels do not match the torchvision sample order")
    observed = observed[:len(truth)].astype(np.int64)
    return observed


def build_federated_data(config: dict) -> FederatedData:
    data, partition, noise = config["data"], config["partition"], config["noise"]
    classes = dataset_num_classes(data["dataset"])
    if classes == 14:
        from .clothing import build_clothing_data

        return build_clothing_data(config)

    images, labels, test_images, test_labels = load_cifar_arrays(
        data["root"], data["dataset"], data.get("download", False), data.get("limit")
    )
    seed = int(config["seed"])
    clients = dirichlet_partition(
        labels,
        int(partition["num_clients"]),
        float(partition["alpha"]),
        int(partition["min_size"]),
        seed,
    )
    if noise["type"] == f"cifar{classes}n":
        field = "worse_label" if classes == 10 else "noisy_label"
        source = Path(noise.get("file", f"cifar{classes}/CIFAR-{classes}_human.pt"))
        if not source.is_absolute():
            source = Path(data["root"]) / source
        observed = _human_labels(source, noise.get("label_set", field), labels, classes)
    else:
        observed = inject_client_noise(
            labels, clients, noise["type"], float(noise["rate"]), classes, seed + 17_171
        )
    end = data.get("test_limit")
    return FederatedData(
        images, test_images[:end], test_labels[:end], observed, clients, classes
    )


def image_transforms(name: str) -> tuple[Callable, Callable]:
    from torchvision import transforms as T

    classes = dataset_num_classes(name)
    if classes == 14:
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        train = [T.Resize(256), T.RandomCrop(224), T.RandomHorizontalFlip()]
        measure = [T.Resize(256), T.CenterCrop(224)]
    else:
        if classes == 10:
            mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        else:
            mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        train = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
        measure = []
    return (
        T.Compose([*train, T.ToTensor(), T.Normalize(mean, std)]),
        T.Compose([*measure, T.ToTensor(), T.Normalize(mean, std)]),
    )


class FederatedArrayDataset:
    def __init__(
        self,
        images: np.ndarray,
        observed_labels: np.ndarray,
        sample_ids: Iterable[int],
        transform: Callable,
    ) -> None:
        self.images = images
        self.labels = np.asarray(observed_labels, dtype=np.int64)
        self.sample_ids = np.asarray(list(sample_ids), dtype=np.int64)
        self.transform = transform
        if len(self.images) != len(self.labels) or len(self.labels) != len(self.sample_ids):
            raise ValueError("Images, labels, and sample IDs must have identical lengths")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        source = self.images[index]
        if isinstance(source, (str, Path)):
            with Image.open(source) as raw:
                image = raw.convert("RGB")
        else:
            image = Image.fromarray(source)
        return self.transform(image), int(self.labels[index]), int(self.sample_ids[index])


def client_dataset(
    data: FederatedData,
    client_id: int,
    transform: Callable,
) -> FederatedArrayDataset:
    indices = data.client_indices[client_id]
    return FederatedArrayDataset(
        data.train_images[indices], data.observed_train_labels[indices], indices, transform
    )


def test_dataset(data: FederatedData, transform: Callable) -> FederatedArrayDataset:
    return FederatedArrayDataset(
        data.test_images,
        data.test_labels,
        np.arange(len(data.test_labels), dtype=np.int64),
        transform,
    )
