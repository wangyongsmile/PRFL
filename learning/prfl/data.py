from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms


class SyntheticImageDataset(Dataset):
    def __init__(self, size: int, num_classes: int, seed: int, image_size: tuple[int, int, int] = (1, 28, 28)) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randn(size, *image_size, generator=generator)
        self.targets = torch.randint(0, num_classes, (size,), generator=generator)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.data[index], int(self.targets[index])


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        return self.dataset[int(self.indices[item])]


class ReferenceDataset(Dataset):
    """Reference subset supporting deterministic label noise and domain shift."""

    def __init__(
        self,
        dataset: Dataset,
        indices: Sequence[int],
        label_overrides: dict[int, int] | None = None,
        shift_type: str = "none",
        shift_level: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.label_overrides = label_overrides or {}
        self.shift_type = shift_type
        self.shift_level = float(shift_level)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def _shift(self, x: torch.Tensor, base_index: int) -> torch.Tensor:
        if self.shift_type == "none" or self.shift_level == 0:
            return x
        if self.shift_type == "gaussian":
            gen = torch.Generator().manual_seed(self.seed + int(base_index))
            noise = torch.randn(x.shape, generator=gen, dtype=x.dtype)
            return x + self.shift_level * noise
        if self.shift_type == "brightness":
            return x + self.shift_level
        if self.shift_type == "contrast":
            return x * (1.0 + self.shift_level)
        if self.shift_type == "invert":
            return -x
        raise ValueError(f"Unsupported reference shift: {self.shift_type}")

    def __getitem__(self, item: int):
        base_index = int(self.indices[item])
        x, y = self.dataset[base_index]
        x = torch.as_tensor(x).clone().detach()
        y = int(self.label_overrides.get(base_index, int(y)))
        return self._shift(x, base_index), y


@dataclass
class DataBundle:
    train_dataset: Dataset
    train_eval_dataset: Dataset
    test_dataset: Dataset
    client_train_groups: dict[int, np.ndarray]
    client_eval_groups: dict[int, np.ndarray]
    reference_pool: np.ndarray
    labels: np.ndarray
    num_classes: int
    client_class_counts: dict[int, list[int]]
    client_dominant_class: dict[int, int]


def _targets(dataset: Dataset) -> np.ndarray:
    target = getattr(dataset, "targets", None)
    if target is None:
        raise ValueError("Dataset must expose a targets attribute")
    if isinstance(target, torch.Tensor):
        return target.cpu().numpy().astype(np.int64)
    return np.asarray(target, dtype=np.int64)


def dataset_labels(dataset: Dataset) -> np.ndarray:
    """Return labels for arbitrary Dataset/Subset/ReferenceDataset objects."""
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def load_datasets(dataset: str, data_dir: str, download: bool, seed: int, fake_train_size: int, fake_test_size: int):
    dataset = dataset.lower()
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if dataset == "fake":
        train = SyntheticImageDataset(fake_train_size, 10, seed)
        train_eval = SyntheticImageDataset(fake_train_size, 10, seed)
        test = SyntheticImageDataset(fake_test_size, 10, seed + 1)
        return train, train_eval, test, 10

    if dataset == "mnist":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
        train = datasets.MNIST(root / "mnist", train=True, download=download, transform=transform)
        train_eval = datasets.MNIST(root / "mnist", train=True, download=download, transform=transform)
        test = datasets.MNIST(root / "mnist", train=False, download=download, transform=transform)
        return train, train_eval, test, 10

    if dataset == "fashionmnist":
        transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
        train = datasets.FashionMNIST(root / "fashionmnist", train=True, download=download, transform=transform)
        train_eval = datasets.FashionMNIST(root / "fashionmnist", train=True, download=download, transform=transform)
        test = datasets.FashionMNIST(root / "fashionmnist", train=False, download=download, transform=transform)
        return train, train_eval, test, 10

    if dataset in {"cifar", "cifar10"}:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ])
        train = datasets.CIFAR10(root / "cifar10", train=True, download=download, transform=train_transform)
        train_eval = datasets.CIFAR10(root / "cifar10", train=True, download=download, transform=eval_transform)
        test = datasets.CIFAR10(root / "cifar10", train=False, download=download, transform=eval_transform)
        return train, train_eval, test, 10

    if dataset == "cifar100":
        mean, std = (0.5071, 0.4866, 0.4409), (0.2673, 0.2564, 0.2762)
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        eval_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        train = datasets.CIFAR100(root / "cifar100", train=True, download=download, transform=train_transform)
        train_eval = datasets.CIFAR100(root / "cifar100", train=True, download=download, transform=eval_transform)
        test = datasets.CIFAR100(root / "cifar100", train=False, download=download, transform=eval_transform)
        return train, train_eval, test, 100

    raise ValueError(f"Unsupported dataset: {dataset}")


def stratified_reference_pool(labels: np.ndarray, total_size: int, num_classes: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total_size = min(int(total_size), len(labels))
    base = total_size // num_classes
    remainder = total_size % num_classes
    selected: list[int] = []
    for c in range(num_classes):
        count = base + (1 if c < remainder else 0)
        class_indices = np.flatnonzero(labels == c)
        if count > len(class_indices):
            raise ValueError(f"Requested {count} reference-pool samples for class {c}, but only {len(class_indices)} are available")
        if count:
            selected.extend(rng.choice(class_indices, count, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def balanced_reference_superpool(labels: np.ndarray, per_class: int, num_classes: int, seed: int) -> np.ndarray:
    """Reserve the same number of samples from every class.

    This is important for the D0 mismatch study: even though a particular D0
    is skewed toward one class, the samples removed from client training stay
    class-balanced, so xi is not confounded with a changed client population.
    """
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    for c in range(num_classes):
        candidates = np.flatnonzero(labels == c)
        if per_class > len(candidates):
            raise ValueError(
                f"Balanced reference superpool needs {per_class} samples/class, "
                f"but class {c} has only {len(candidates)}. Reduce --reference-size "
                "or --reference-superpool-mismatch-max."
            )
        selected.extend(rng.choice(candidates, per_class, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=np.int64)


def iid_partition(indices: np.ndarray, num_users: int, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(indices, dtype=np.int64).copy()
    rng.shuffle(shuffled)
    return {i: arr.astype(np.int64) for i, arr in enumerate(np.array_split(shuffled, num_users))}


def shard_partition(indices: np.ndarray, labels: np.ndarray, num_users: int, shards_per_user: int, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    sorted_indices = indices[np.argsort(labels[indices], kind="stable")]
    num_shards = num_users * shards_per_user
    shards = [arr.astype(np.int64) for arr in np.array_split(sorted_indices, num_shards)]
    order = rng.permutation(num_shards)
    groups: dict[int, np.ndarray] = {}
    for user in range(num_users):
        user_shards = [shards[int(order[user * shards_per_user + j])] for j in range(shards_per_user)]
        groups[user] = np.concatenate(user_shards) if user_shards else np.array([], dtype=np.int64)
    return groups


def one_class_partition(
    indices: np.ndarray,
    labels: np.ndarray,
    num_users: int,
    num_classes: int,
    seed: int,
) -> dict[int, np.ndarray]:
    """Exact class-wise Non-IID partition used by the manuscript.

    Each client receives samples from exactly one class. For num_users equal to
    num_classes, client i receives class i. If num_users is a multiple of
    num_classes, each class is split among the same number of clients.
    """
    if num_users < num_classes or num_users % num_classes != 0:
        raise ValueError(
            "one_class partition requires --num-users to be a positive multiple "
            f"of the number of classes ({num_classes}); got {num_users}"
        )
    users_per_class = num_users // num_classes
    rng = np.random.default_rng(seed)
    groups: dict[int, np.ndarray] = {}
    for c in range(num_classes):
        class_indices = np.asarray(indices[labels[indices] == c], dtype=np.int64).copy()
        rng.shuffle(class_indices)
        chunks = np.array_split(class_indices, users_per_class)
        for j, chunk in enumerate(chunks):
            client = c * users_per_class + j
            groups[int(client)] = np.asarray(chunk, dtype=np.int64)
    return groups


def dirichlet_partition(
    indices: np.ndarray,
    labels: np.ndarray,
    num_users: int,
    num_classes: int,
    alpha: float,
    seed: int,
    min_size: int = 2,
) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    for _ in range(200):
        buckets: list[list[int]] = [[] for _ in range(num_users)]
        for c in range(num_classes):
            class_indices = indices[labels[indices] == c].copy()
            rng.shuffle(class_indices)
            proportions = rng.dirichlet(np.full(num_users, alpha))
            split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
            parts = np.split(class_indices, split_points)
            for user, part in enumerate(parts):
                buckets[user].extend(part.tolist())
        if min(map(len, buckets)) >= min_size:
            return {i: np.asarray(v, dtype=np.int64) for i, v in enumerate(buckets)}
    raise RuntimeError("Unable to construct a Dirichlet partition with the requested minimum client size")




def balanced_dirichlet_partition(
    indices: np.ndarray,
    labels: np.ndarray,
    num_users: int,
    num_classes: int,
    alpha: float,
    seed: int,
) -> dict[int, np.ndarray]:
    """Dirichlet label heterogeneity with (nearly) equal client sample counts.

    The ordinary Dirichlet splitter can create very different client dataset sizes.
    With a fixed number of local epochs, that also changes the number of SGD steps
    and therefore the update norm, which can confound distance-based selection.
    This diagnostic partition keeps client sizes equal up to one sample while
    retaining heterogeneous class preferences drawn from a Dirichlet distribution.
    """
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=np.int64)
    quotas = np.full(num_users, len(indices) // num_users, dtype=int)
    quotas[: len(indices) % num_users] += 1

    class_pools: dict[int, list[int]] = {}
    for c in range(num_classes):
        vals = indices[labels[indices] == c].copy()
        rng.shuffle(vals)
        class_pools[c] = vals.tolist()

    preferences = rng.dirichlet(np.full(num_classes, alpha), size=num_users)
    buckets: list[list[int]] = [[] for _ in range(num_users)]

    # Randomize client order so any depletion effect is not tied to client id.
    client_order = rng.permutation(num_users)
    for user in client_order:
        target = int(quotas[user])
        while len(buckets[user]) < target:
            available = np.asarray([c for c in range(num_classes) if class_pools[c]], dtype=np.int64)
            if available.size == 0:
                break
            weights = preferences[user, available].astype(np.float64)
            if weights.sum() <= 0:
                weights = np.ones_like(weights, dtype=np.float64)
            weights /= weights.sum()
            c = int(rng.choice(available, p=weights))
            buckets[user].append(class_pools[c].pop())

    # If numerical/depletion effects leave any samples, fill clients with remaining quota.
    leftovers: list[int] = []
    for vals in class_pools.values():
        leftovers.extend(vals)
    rng.shuffle(leftovers)
    cursor = 0
    for user in range(num_users):
        need = int(quotas[user]) - len(buckets[user])
        if need > 0:
            buckets[user].extend(leftovers[cursor: cursor + need])
            cursor += need
    if cursor != len(leftovers):
        raise RuntimeError('balanced_dirichlet_partition failed to consume all samples')

    return {i: np.asarray(v, dtype=np.int64) for i, v in enumerate(buckets)}

def holdout_groups(groups: dict[int, np.ndarray], ratio: float, seed: int) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train_groups: dict[int, np.ndarray] = {}
    eval_groups: dict[int, np.ndarray] = {}
    for user, values in groups.items():
        values = np.asarray(values, dtype=np.int64).copy()
        rng.shuffle(values)
        if len(values) <= 1 or ratio <= 0:
            train_groups[user] = values
            eval_groups[user] = np.array([], dtype=np.int64)
            continue
        eval_count = max(1, int(round(len(values) * ratio)))
        eval_count = min(eval_count, len(values) - 1)
        eval_groups[user] = values[:eval_count]
        train_groups[user] = values[eval_count:]
    return train_groups, eval_groups


def _client_class_stats(groups: dict[int, np.ndarray], labels: np.ndarray, num_classes: int) -> tuple[dict[int, list[int]], dict[int, int]]:
    counts: dict[int, list[int]] = {}
    dominant: dict[int, int] = {}
    for client, idxs in groups.items():
        hist = np.bincount(labels[np.asarray(idxs, dtype=np.int64)], minlength=num_classes)
        counts[int(client)] = hist.astype(int).tolist()
        dominant[int(client)] = int(hist.argmax()) if hist.sum() else -1
    return counts, dominant


def _mismatch_probabilities(num_classes: int, xi: float, dominant_class: int) -> np.ndarray:
    if not 0.0 <= xi < 1.0:
        raise ValueError("--reference-mismatch-level must satisfy 0 <= xi < 1")
    if not 0 <= dominant_class < num_classes:
        raise ValueError(f"dominant class {dominant_class} is outside [0,{num_classes - 1}]")
    probs = np.full(num_classes, (1.0 - xi) / num_classes, dtype=np.float64)
    probs[dominant_class] = 1.0 / num_classes + xi * (1.0 - 1.0 / num_classes)
    probs /= probs.sum()
    return probs


def _largest_remainder_counts(total: int, probs: np.ndarray) -> np.ndarray:
    raw = probs * int(total)
    counts = np.floor(raw).astype(int)
    remainder = int(total) - int(counts.sum())
    if remainder > 0:
        order = np.argsort(-(raw - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def prepare_data(args) -> DataBundle:
    train, train_eval, test, num_classes = load_datasets(
        args.dataset,
        args.data_dir,
        args.download,
        args.seed,
        args.fake_train_size,
        args.fake_test_size,
    )
    labels = _targets(train)

    ref_size = int(getattr(args, "reference_size", 0) or 0)
    fixed_pool_size = int(getattr(args, "reference_pool_size", 0) or 0)
    xi_max = float(getattr(args, "reference_superpool_mismatch_max", -1.0))
    if fixed_pool_size > 0:
        # Reference sensitivity studies must keep the client population fixed.
        # Reserve one balanced superpool of a fixed size before client partitioning,
        # independent of the particular D0 size used by the current run.
        reference_pool = stratified_reference_pool(labels, fixed_pool_size, num_classes, args.partition_seed)
    elif ref_size > 0 and xi_max >= 0.0:
        dominant_need = int(np.ceil((1.0 / num_classes + xi_max * (1.0 - 1.0 / num_classes)) * ref_size))
        reference_pool = balanced_reference_superpool(labels, dominant_need, num_classes, args.partition_seed)
    else:
        pool_ratio = max(float(getattr(args, "reference_pool_ratio", 0.02)), float(getattr(args, "reference_ratio", 0.01)))
        pool_size = max(num_classes, int(round(pool_ratio * len(labels))))
        reference_pool = stratified_reference_pool(labels, pool_size, num_classes, args.partition_seed)

    client_indices = np.setdiff1d(np.arange(len(labels), dtype=np.int64), reference_pool, assume_unique=False)

    if args.partition == "iid":
        groups = iid_partition(client_indices, args.num_users, args.partition_seed)
    elif args.partition == "shard":
        groups = shard_partition(client_indices, labels, args.num_users, args.shards_per_user, args.partition_seed)
    elif args.partition == "dirichlet":
        groups = dirichlet_partition(client_indices, labels, args.num_users, num_classes, args.dirichlet_alpha, args.partition_seed)
    elif args.partition == "dirichlet_equal":
        groups = balanced_dirichlet_partition(client_indices, labels, args.num_users, num_classes, args.dirichlet_alpha, args.partition_seed)
    elif args.partition == "one_class":
        groups = one_class_partition(client_indices, labels, args.num_users, num_classes, args.partition_seed)
    else:
        raise ValueError(f"Unsupported partition: {args.partition}")

    train_groups, eval_groups = holdout_groups(groups, args.client_holdout_ratio, args.partition_seed + 991)
    class_counts, dominant = _client_class_stats(train_groups, labels, num_classes)
    return DataBundle(
        train,
        train_eval,
        test,
        train_groups,
        eval_groups,
        reference_pool,
        labels,
        num_classes,
        class_counts,
        dominant,
    )


def _allocation_weights(num_classes: int, imbalance_ratio: float) -> np.ndarray:
    if num_classes == 1 or imbalance_ratio <= 1:
        return np.ones(num_classes) / num_classes
    ranks = np.linspace(0.0, 1.0, num_classes)
    weights = imbalance_ratio ** (-ranks)
    return weights / weights.sum()


def _select_reference_candidates(candidates: np.ndarray, count: int, seed: int, nested: bool) -> list[int]:
    """Select unique reference indices, optionally as a deterministic prefix.

    The prefix mode makes D0(size=a) a subset of D0(size=b) for a<b when
    the same fixed reference superpool and seed are used.  This is useful for
    one-factor-at-a-time D0-size sensitivity experiments.
    """
    candidates = np.asarray(candidates, dtype=np.int64)
    if count > len(candidates):
        raise RuntimeError(f"Reference candidate pool has {len(candidates)}, requested {count}")
    local_rng = np.random.default_rng(seed)
    if nested:
        ordered = candidates.copy()
        local_rng.shuffle(ordered)
        return ordered[:int(count)].tolist()
    return local_rng.choice(candidates, int(count), replace=False).tolist()


def build_reference_dataset(bundle: DataBundle, args) -> tuple[ReferenceDataset, dict]:
    rng = np.random.default_rng(args.reference_seed)
    nested_sampling = bool(getattr(args, "reference_nested_sampling", False))
    ref_size = args.reference_size if args.reference_size > 0 else max(1, int(round(args.reference_ratio * len(bundle.labels))))
    mismatch = float(getattr(args, "reference_mismatch_level", -1.0))
    dominant_class = int(getattr(args, "reference_dominant_class", 0))

    # The generic mismatch-level branch and the explicit missing-class / imbalance
    # controls are alternative class-allocation mechanisms.  Fail loudly instead
    # of silently ignoring the explicit factor under study.
    if mismatch >= 0.0 and (int(getattr(args, "reference_missing_classes", 0)) > 0 or
                            abs(float(getattr(args, "reference_imbalance_ratio", 1.0)) - 1.0) > 1e-12):
        raise RuntimeError(
            "--reference-mismatch-level >= 0 overrides --reference-missing-classes and "
            "--reference-imbalance-ratio. For missing-class or imbalance sensitivity, "
            "set --reference-mismatch-level -1."
        )

    selected: list[int] = []
    missing_classes: list[int] = []
    requested_counts: list[int]
    target_probs: list[float]

    if mismatch >= 0.0:
        probs = _mismatch_probabilities(bundle.num_classes, mismatch, dominant_class)
        counts = _largest_remainder_counts(ref_size, probs)
        requested_counts = counts.astype(int).tolist()
        target_probs = probs.tolist()
        for c, count in enumerate(counts):
            if count <= 0:
                continue
            candidates = bundle.reference_pool[bundle.labels[bundle.reference_pool] == c]
            if count > len(candidates):
                raise RuntimeError(
                    f"D0 needs {count} unique samples from class {c}, but the balanced superpool has {len(candidates)}. "
                    "Increase --reference-superpool-mismatch-max before data partitioning or reduce --reference-size."
                )
            selected.extend(_select_reference_candidates(candidates, int(count), args.reference_seed + 10007 * int(c), nested_sampling))
    else:
        classes = np.arange(bundle.num_classes)
        missing = min(args.reference_missing_classes, max(0, bundle.num_classes - 1))
        # Use a fixed class permutation so missing-class sets are nested across a
        # severity sweep (e.g., M=1 is a subset of M=2, which is a subset of M=4).
        # A dedicated RNG keeps this choice independent of D0 sample shuffling and
        # label-noise sampling.
        missing_rng = np.random.default_rng(args.reference_seed + 424242)
        missing_order = missing_rng.permutation(classes)
        missing_classes = sorted(missing_order[:missing].tolist()) if missing else []
        active = np.asarray([c for c in classes if c not in missing_classes], dtype=np.int64)
        weights = _allocation_weights(len(active), args.reference_imbalance_ratio)
        # Use deterministic largest-remainder allocation instead of a multinomial
        # draw.  The nominal balanced D0 should be exactly class-balanced (up to
        # an unavoidable one-sample remainder), and the requested factor level
        # should not be confounded by random class-count fluctuations.  This also
        # avoids requesting > ref_size/num_classes samples from a class when the
        # reserved nominal superpool contains exactly that many samples/class.
        counts = _largest_remainder_counts(ref_size, weights)
        requested_counts = [0] * bundle.num_classes
        target_probs = [0.0] * bundle.num_classes
        for c, count, prob in zip(active, counts, weights):
            requested_counts[int(c)] = int(count)
            target_probs[int(c)] = float(prob)
            if count == 0:
                continue
            candidates = bundle.reference_pool[bundle.labels[bundle.reference_pool] == c]
            if count > len(candidates):
                raise RuntimeError(f"Reference pool for class {c} has {len(candidates)}, requested {count}")
            selected.extend(_select_reference_candidates(candidates, int(count), args.reference_seed + 10007 * int(c), nested_sampling))

    if not selected:
        raise RuntimeError("The reference dataset is empty")
    selected_array = np.asarray(selected, dtype=np.int64)
    rng.shuffle(selected_array)

    label_overrides: dict[int, int] = {}
    noise_count = int(round(args.reference_label_noise * len(selected_array)))
    if noise_count > 0:
        noisy_positions = rng.choice(len(selected_array), noise_count, replace=False)
        for pos in noisy_positions:
            base_index = int(selected_array[pos])
            original = int(bundle.labels[base_index])
            replacement = int(rng.integers(0, bundle.num_classes - 1))
            if replacement >= original:
                replacement += 1
            label_overrides[base_index] = replacement

    dataset = ReferenceDataset(
        bundle.train_eval_dataset,
        selected_array,
        label_overrides=label_overrides,
        shift_type=args.reference_domain_shift,
        shift_level=args.reference_shift_level,
        seed=args.reference_seed,
    )
    original_labels = bundle.labels[selected_array]
    effective_labels = np.asarray([label_overrides.get(int(i), int(bundle.labels[int(i)])) for i in selected_array])
    class_counts = np.bincount(effective_labels, minlength=bundle.num_classes).astype(int).tolist()
    original_class_counts = np.bincount(original_labels, minlength=bundle.num_classes).astype(int).tolist()
    info = {
        "size": len(selected_array),
        "mismatch_level": mismatch,
        "dominant_class": dominant_class,
        "target_class_probabilities": target_probs,
        "requested_class_counts": requested_counts,
        "original_class_counts": original_class_counts,
        "effective_class_counts": class_counts,
        "missing_classes": missing_classes,
        "missing_class_order": [int(x) for x in (missing_order.tolist() if mismatch < 0.0 else [])],
        "label_noise": args.reference_label_noise,
        "imbalance_ratio": args.reference_imbalance_ratio,
        "domain_shift": args.reference_domain_shift,
        "shift_level": args.reference_shift_level,
        "unique_base_samples": int(len(np.unique(selected_array))),
        "duplicates": int(len(selected_array) - len(np.unique(selected_array))),
        "reference_pool_size": int(len(bundle.reference_pool)),
        "nested_sampling": nested_sampling,
        "selected_base_indices": [int(x) for x in selected_array.tolist()],
    }
    return dataset, info
