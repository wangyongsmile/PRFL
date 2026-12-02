from __future__ import annotations

import random
import time
from contextlib import contextmanager
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import torch.nn.functional as F

from .data import IndexedDataset, dataset_labels
from .state import StateVectorizer


def set_seed(seed: int, deterministic: bool = True, cudnn_benchmark: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark) and not bool(deterministic)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@contextmanager
def _deterministic_torch_rng(seed: int, device: torch.device):
    """Make one local-training call reproducible without contaminating later calls.

    With num_workers=0 this also makes torchvision random crop/flip operations
    reproducible. This matters for counterfactual clean updates: attacked and
    clean versions of the same client should differ because of the attack, not
    because they happened to see different random augmentations.
    """
    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        yield


def _make_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def poison_labels(labels: torch.Tensor, attack_type: str, num_classes: int, generator: torch.Generator) -> torch.Tensor:
    if attack_type == "targeted_label_flip":
        return (num_classes - 1) - labels
    if attack_type == "random_label":
        random_labels = torch.randint(0, num_classes - 1, labels.shape, generator=generator, device=labels.device)
        return random_labels + (random_labels >= labels).long()
    return labels


def train_update_on_dataset(
    model_factory: Callable[[], nn.Module],
    global_state: dict[str, torch.Tensor],
    vectorizer: StateVectorizer,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    local_epochs: int,
    lr: float,
    momentum: float,
    seed: int,
    malicious: bool = False,
    attack_type: str = "none",
    attack_scale: float = 1.0,
    num_classes: int = 10,
    class_weights: torch.Tensor | None = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    use_amp: bool = False,
    workspace_model: nn.Module | None = None,
    max_steps: int = 0,
) -> tuple[torch.Tensor, float]:
    _sync(device)
    start = time.perf_counter()

    if local_epochs <= 0:
        raise ValueError("local_epochs must be positive")

    with _deterministic_torch_rng(seed, device):
        model = workspace_model if workspace_model is not None else model_factory().to(device)
        model.load_state_dict(global_state, strict=True)
        model.train()

        loader_generator = torch.Generator().manual_seed(seed)
        loader = DataLoader(
            dataset,
            batch_size=max(1, min(int(batch_size), len(dataset))),
            shuffle=True,
            num_workers=max(0, int(num_workers)),
            pin_memory=bool(pin_memory),
            persistent_workers=False,
            generator=loader_generator,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
        label_generator = torch.Generator(device=device).manual_seed(seed + 12345)
        weight = class_weights.to(device, non_blocking=pin_memory) if class_weights is not None else None
        amp_enabled = bool(use_amp and device.type == "cuda")
        scaler = _make_grad_scaler(amp_enabled)

        steps_done = 0
        # Default behavior is epoch based.  When max_steps>0 we instead execute
        # the same number of optimizer steps for every client/reference batch.
        # This is a diagnostic option for separating statistical heterogeneity
        # from update-scale differences caused purely by unequal dataset sizes.
        epoch_id = 0
        while True:
            if max_steps <= 0 and epoch_id >= local_epochs:
                break
            if max_steps > 0 and steps_done >= max_steps:
                break
            for images, labels in loader:
                images = images.to(device, non_blocking=pin_memory)
                labels = labels.to(device, non_blocking=pin_memory).long()
                if malicious and attack_type in {"targeted_label_flip", "random_label"}:
                    labels = poison_labels(labels, attack_type, num_classes, label_generator)
                optimizer.zero_grad(set_to_none=True)
                with _autocast(amp_enabled):
                    logits = model(images)
                    loss = F.cross_entropy(logits, labels, weight=weight)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                steps_done += 1
                if max_steps > 0 and steps_done >= max_steps:
                    break
            epoch_id += 1

        update = vectorizer.delta_to_vector(model.state_dict(), global_state, target_device=device)
        if malicious and attack_type == "sign_flip":
            update = -float(attack_scale) * update
        elif malicious and attack_type == "gaussian":
            gen = torch.Generator(device=device).manual_seed(seed + 54321)
            sigma = update.std().item() if update.numel() > 1 else 1.0
            update = update + float(attack_scale) * sigma * torch.randn(update.shape, generator=gen, device=device)

    _sync(device)
    return update, time.perf_counter() - start


def train_client_update(
    model_factory: Callable[[], nn.Module],
    global_state: dict[str, torch.Tensor],
    vectorizer: StateVectorizer,
    base_dataset: Dataset,
    indices: np.ndarray,
    **kwargs,
) -> tuple[torch.Tensor, float]:
    return train_update_on_dataset(
        model_factory,
        global_state,
        vectorizer,
        IndexedDataset(base_dataset, indices),
        **kwargs,
    )


def clip_vector(vector: torch.Tensor, max_norm: float) -> torch.Tensor:
    if max_norm <= 0:
        return vector
    norm = vector.norm(p=2)
    if norm <= max_norm:
        return vector
    return vector * (max_norm / (norm + 1e-12))


def geometric_median(points: torch.Tensor, max_iter: int = 50, tol: float = 1e-5) -> torch.Tensor:
    current = points.mean(dim=0)
    for _ in range(max_iter):
        distances = torch.norm(points - current, dim=1).clamp_min(1e-12)
        weights = 1.0 / distances
        candidate = (points * weights[:, None]).sum(dim=0) / weights.sum()
        if torch.norm(candidate - current) <= tol * max(1.0, torch.norm(current).item()):
            current = candidate
            break
        current = candidate
    return current


def _class_weights_from_labels(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels.astype(np.int64), minlength=num_classes).astype(np.float64)
    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero = counts > 0
    # Every represented class receives the same total contribution.
    weights[nonzero] = len(labels) / (max(1, int(nonzero.sum())) * counts[nonzero])
    return torch.tensor(weights, dtype=torch.float32)


def _random_reference_batches(length: int, num_minibatches: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    all_indices = np.arange(length, dtype=np.int64)
    rng.shuffle(all_indices)
    return [part for part in np.array_split(all_indices, max(1, min(num_minibatches, length))) if len(part)]


def _stratified_reference_batches(dataset: Dataset, num_classes: int, num_minibatches: int, seed: int) -> list[np.ndarray]:
    """Distribute every class as evenly as possible across reference mini-batches."""
    rng = np.random.default_rng(seed)
    labels = dataset_labels(dataset)
    b = max(1, min(int(num_minibatches), len(dataset)))
    buckets: list[list[int]] = [[] for _ in range(b)]
    for c in range(num_classes):
        idxs = np.flatnonzero(labels == c).astype(np.int64)
        rng.shuffle(idxs)
        parts = np.array_split(idxs, b)
        for j, part in enumerate(parts):
            buckets[j].extend(part.tolist())
    result: list[np.ndarray] = []
    for bucket in buckets:
        if not bucket:
            continue
        arr = np.asarray(bucket, dtype=np.int64)
        rng.shuffle(arr)
        result.append(arr)
    return result


def compute_reference_update(
    model_factory: Callable[[], nn.Module],
    global_state: dict[str, torch.Tensor],
    vectorizer: StateVectorizer,
    reference_dataset: Dataset,
    device: torch.device,
    batch_size: int,
    local_epochs: int,
    lr: float,
    momentum: float,
    seed: int,
    num_classes: int,
    num_minibatches: int,
    estimator: str,
    clip_norm: float,
    gm_iterations: int,
    class_balanced: bool,
    batching: str = "stratified",
    num_workers: int = 0,
    pin_memory: bool = False,
    use_amp: bool = False,
    workspace_model: nn.Module | None = None,
    max_steps: int = 0,
) -> tuple[torch.Tensor, list[torch.Tensor], float]:
    _sync(device)
    start = time.perf_counter()

    if batching == "stratified":
        batches = _stratified_reference_batches(reference_dataset, num_classes, num_minibatches, seed)
    elif batching == "random":
        batches = _random_reference_batches(len(reference_dataset), num_minibatches, seed)
    else:
        raise ValueError(f"Unsupported reference batching mode: {batching}")

    raw_updates: list[torch.Tensor] = []
    reference_model = workspace_model if workspace_model is not None else model_factory().to(device)
    all_labels = dataset_labels(reference_dataset)

    for batch_id, part in enumerate(batches):
        subset = Subset(reference_dataset, part.tolist())
        class_weights = _class_weights_from_labels(all_labels[part], num_classes) if class_balanced else None
        update, _ = train_update_on_dataset(
            model_factory,
            global_state,
            vectorizer,
            subset,
            device=device,
            batch_size=min(batch_size, len(part)),
            local_epochs=local_epochs,
            lr=lr,
            momentum=momentum,
            seed=seed + batch_id * 997,
            malicious=False,
            attack_type="none",
            attack_scale=1.0,
            num_classes=num_classes,
            class_weights=class_weights,
            num_workers=num_workers,
            pin_memory=pin_memory,
            use_amp=use_amp,
            workspace_model=reference_model,
            max_steps=max_steps,
        )
        raw_updates.append(update)

    points = torch.stack(raw_updates)
    clipped = torch.stack([clip_vector(v, clip_norm) for v in raw_updates])
    if estimator == "mean":
        guide = points.mean(dim=0)
    elif estimator == "clipped_mean":
        guide = clipped.mean(dim=0)
    elif estimator == "coordinate_median":
        guide = clipped.median(dim=0).values
    elif estimator == "geometric_median":
        guide = geometric_median(clipped, max_iter=gm_iterations)
    else:
        raise ValueError(f"Unsupported reference estimator: {estimator}")

    _sync(device)
    return guide, raw_updates, time.perf_counter() - start
