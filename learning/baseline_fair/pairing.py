from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from prfl.data import build_reference_dataset, prepare_data
from prfl.experiment import _select_malicious_clients
from prfl.models import build_model_factory
from prfl.training import set_seed


def _hash_bytes(parts: list[bytes]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()


def hash_state(state: dict[str, torch.Tensor]) -> str:
    parts: list[bytes] = []
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        parts.extend(
            [
                key.encode("utf-8"),
                str(t.dtype).encode("ascii"),
                np.asarray(t.shape, dtype=np.int64).tobytes(),
                t.numpy().tobytes(),
            ]
        )
    return _hash_bytes(parts)


def hash_partition(groups: dict[int, np.ndarray]) -> str:
    parts: list[bytes] = []
    for client in sorted(groups):
        arr = np.asarray(groups[client], dtype=np.int64)
        parts.extend([str(client).encode("ascii"), arr.tobytes()])
    return _hash_bytes(parts)


def hash_reference(reference_info: dict[str, Any]) -> str:
    payload = {
        "size": reference_info.get("size"),
        "selected_base_indices": reference_info.get("selected_base_indices", []),
        "effective_class_counts": reference_info.get("effective_class_counts", []),
        "label_noise": reference_info.get("label_noise"),
        "imbalance_ratio": reference_info.get("imbalance_ratio"),
        "missing_classes": reference_info.get("missing_classes", []),
        "domain_shift": reference_info.get("domain_shift"),
        "shift_level": reference_info.get("shift_level"),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def create_pairing_snapshot(args, output_path: str | Path) -> dict[str, Any]:
    """Rebuild the deterministic shared inputs and save exact pairing hashes.

    The call order mirrors the current PRFL experiment runner through model
    initialization, so the model-state fingerprint is directly comparable to
    the run protocol without editing the core experiment code.
    """
    set_seed(args.seed, deterministic=args.deterministic, cudnn_benchmark=args.cudnn_benchmark)
    bundle = prepare_data(args)
    args.num_classes = bundle.num_classes
    _, reference_info = build_reference_dataset(bundle, args)

    model_factory = build_model_factory(args.dataset, args.model, bundle.num_classes)
    global_model = model_factory()
    # Mirror creation order of the current core runner. The extra workspaces do
    # not change the already-captured global state but preserve the audit logic.
    _ = model_factory()
    _ = model_factory()
    _ = model_factory()
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}

    rng = np.random.default_rng(args.seed)
    malicious_clients = _select_malicious_clients(args, bundle, rng)

    if args.attack_type == "targeted_label_flip":
        attack_mapping: Any = {str(i): int(bundle.num_classes - 1 - i) for i in range(bundle.num_classes)}
    elif args.attack_type == "random_label":
        attack_mapping = "deterministic random incorrect label per sample using each client/round training seed"
    else:
        attack_mapping = args.attack_type

    snapshot = {
        "seed": int(args.seed),
        "dataset": args.dataset,
        "model": args.model,
        "partition": args.partition,
        "dirichlet_alpha": float(args.dirichlet_alpha),
        "partition_seed": int(args.partition_seed),
        "reference_seed": int(args.reference_seed),
        "model_init_sha256": hash_state(global_state),
        "client_partition_sha256": hash_partition(bundle.client_train_groups),
        "reference_dataset_sha256": hash_reference(reference_info),
        "malicious_clients": sorted(int(x) for x in malicious_clients),
        "attack_type": args.attack_type,
        "attack_mapping": attack_mapping,
        "reference_size": int(reference_info.get("size", args.reference_size)),
        "reference_effective_class_counts": reference_info.get("effective_class_counts", []),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot
