from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from prfl.aggregators import aggregate_updates
from prfl.data import build_reference_dataset, prepare_data
from prfl.metrics import evaluate_model
from prfl.models import build_model_factory
from prfl.state import StateVectorizer
from prfl.training import (
    compute_reference_update,
    set_seed,
    train_client_update,
    train_update_on_dataset,
)


VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "A0": {
        "variant": "full_prfl",
        "reference_condition": "nominal",
        "reference_imbalance_ratio": 1.0,
        "guide_mode": "robust",
        "filter_mode": "ksgq_topk",
        "aggregation_mode": "secure_selected_mean_abstraction",
    },
    "A1": {
        "variant": "no_ksgq",
        "reference_condition": "nominal",
        "reference_imbalance_ratio": 1.0,
        "guide_mode": "robust",
        "filter_mode": "all_clients",
        "aggregation_mode": "secure_all_mean_abstraction",
    },
    "A2": {
        "variant": "naive_reference",
        "reference_condition": "nominal",
        "reference_imbalance_ratio": 1.0,
        "guide_mode": "naive_full_reference",
        "filter_mode": "ksgq_topk",
        "aggregation_mode": "secure_selected_mean_abstraction",
    },
    "A3": {
        "variant": "plaintext_aggregation",
        "reference_condition": "nominal",
        "reference_imbalance_ratio": 1.0,
        "guide_mode": "robust",
        "filter_mode": "ksgq_topk",
        "aggregation_mode": "plaintext_selected_mean",
    },
    "B1": {
        "variant": "naive_reference_imbalance20",
        "reference_condition": "imbalance20",
        "reference_imbalance_ratio": 20.0,
        "guide_mode": "naive_full_reference",
        "filter_mode": "ksgq_topk",
        "aggregation_mode": "secure_selected_mean_abstraction",
    },
}


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Use a CUDA-enabled PyTorch build or pass --device cpu for diagnostics."
        )
    return device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _runtime_info(device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "selected_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        out.update({"gpu_name": p.name, "gpu_total_memory_gb": p.total_memory / (1024 ** 3)})
    return out


def _json_safe(value: Any):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value)}")


def _hash_bytes(parts: list[bytes]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part)
    return h.hexdigest()


def _hash_state(state: dict[str, torch.Tensor]) -> str:
    parts: list[bytes] = []
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        parts.extend([key.encode("utf-8"), str(t.dtype).encode("ascii"), np.asarray(t.shape, dtype=np.int64).tobytes(), t.numpy().tobytes()])
    return _hash_bytes(parts)


def _hash_client_partition(groups: dict[int, np.ndarray]) -> str:
    parts: list[bytes] = []
    for client in sorted(groups):
        arr = np.sort(np.asarray(groups[client], dtype=np.int64))
        parts.extend([np.asarray([int(client), len(arr)], dtype=np.int64).tobytes(), arr.tobytes()])
    return _hash_bytes(parts)


def _hash_reference_info(reference_info: dict[str, Any]) -> str:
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
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _select_malicious_clients(args, bundle, rng: np.random.Generator) -> set[int]:
    count = int(round(float(args.malicious_fraction) * int(args.num_users)))
    count = max(0, min(count, int(args.num_users)))
    if count == 0:
        return set()
    mode = getattr(args, "malicious_selection", "random")
    if mode == "random":
        return set(int(x) for x in rng.choice(args.num_users, count, replace=False).tolist())
    if mode == "stratified_by_class":
        # Match the core experiment implementation's intent without modifying it.
        by_class: dict[int, list[int]] = {}
        for i, c in enumerate(bundle.client_dominant_class):
            by_class.setdefault(int(c), []).append(int(i))
        classes = sorted(by_class)
        selected: list[int] = []
        while len(selected) < count:
            progressed = False
            for c in classes:
                candidates = [i for i in by_class[c] if i not in selected]
                if candidates:
                    selected.append(int(rng.choice(candidates)))
                    progressed = True
                    if len(selected) == count:
                        break
            if not progressed:
                break
        return set(selected)
    raise ValueError(f"Unsupported malicious_selection: {mode}")


def _client_distribution_frame(bundle, malicious_clients: set[int]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for client in range(len(bundle.client_class_counts)):
        row: dict[str, Any] = {
            "client": client,
            "malicious": client in malicious_clients,
            "dominant_class": int(bundle.client_dominant_class[client]),
            "train_samples": int(sum(bundle.client_class_counts[client])),
        }
        for c, count in enumerate(bundle.client_class_counts[client]):
            row[f"class_{c}"] = int(count)
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_robust_reference(args, model_factory, global_state, vectorizer, reference_dataset, device, reference_workspace_model, round_id: int):
    return compute_reference_update(
        model_factory,
        global_state,
        vectorizer,
        reference_dataset,
        device=device,
        batch_size=args.reference_batch_size,
        local_epochs=args.reference_local_ep,
        lr=args.lr,
        momentum=args.momentum,
        seed=args.reference_seed + round_id * 1009,
        num_classes=args.num_classes,
        num_minibatches=args.reference_minibatches,
        estimator="geometric_median",
        clip_norm=args.reference_clip_norm,
        gm_iterations=args.geometric_median_iterations,
        class_balanced=True,
        batching="stratified",
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory and device.type == "cuda"),
        use_amp=args.amp,
        workspace_model=reference_workspace_model,
        max_steps=args.reference_steps_resolved,
    )


def _compute_naive_reference(args, model_factory, global_state, vectorizer, reference_dataset, device, reference_workspace_model, round_id: int):
    """Whole-D0 ordinary reference update used only by the ablation.

    This disables all three robust-estimator components requested by the user:
    no class-balanced loss, no reference-gradient clipping, and no geometric
    median.  It deliberately trains on the entire *same* D0 rather than on one
    randomly chosen minibatch.
    """
    _sync(device)
    start = time.perf_counter()
    update, _ = train_update_on_dataset(
        model_factory,
        global_state,
        vectorizer,
        reference_dataset,
        device=device,
        batch_size=args.reference_batch_size,
        local_epochs=args.reference_local_ep,
        lr=args.lr,
        momentum=args.momentum,
        seed=args.reference_seed + round_id * 1009,
        malicious=False,
        attack_type="none",
        attack_scale=1.0,
        num_classes=args.num_classes,
        class_weights=None,
        num_workers=args.num_workers,
        pin_memory=bool(args.pin_memory and device.type == "cuda"),
        use_amp=args.amp,
        workspace_model=reference_workspace_model,
        max_steps=args.reference_steps_resolved,
    )
    _sync(device)
    return update, [update], time.perf_counter() - start


def _tail_summary(rows: list[dict[str, Any]], tail_rounds: int) -> dict[str, float]:
    tail_n = max(1, min(int(tail_rounds), len(rows)))
    tail = rows[-tail_n:]
    def mean(key: str) -> float:
        arr = np.asarray([float(r[key]) for r in tail], dtype=float)
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else float("nan")
    return {
        "tail_rounds": tail_n,
        "Acc": 100.0 * mean("accuracy"),
        "ASR": 100.0 * mean("asr"),
        "BRR": 100.0 * mean("brr"),
        "MAR": 100.0 * mean("mar"),
        "reference_gradient_norm": mean("reference_gradient_norm"),
    }


def run_variant(args, variant_code: str) -> Path:
    if variant_code not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant {variant_code}; choose from {sorted(VARIANT_SPECS)}")
    spec = VARIANT_SPECS[variant_code]
    args.reference_imbalance_ratio = float(spec["reference_imbalance_ratio"])
    args.reference_label_noise = 0.0
    args.reference_missing_classes = 0
    args.reference_domain_shift = "none"
    args.reference_shift_level = 0.0
    args.reference_size = 600
    args.reference_pool_size = 3000
    args.reference_nested_sampling = True
    args.reference_mismatch_level = -1.0
    args.reference_superpool_mismatch_max = -1.0
    args.reference_estimator = "geometric_median" if spec["guide_mode"] == "robust" else "mean"
    args.reference_class_balanced = bool(spec["guide_mode"] == "robust")
    args.reference_batched_robust = bool(spec["guide_mode"] == "robust")
    args.ablation_variant_code = variant_code
    args.ablation_variant = spec["variant"]
    args.reference_condition = spec["reference_condition"]
    args.guide_mode = spec["guide_mode"]
    args.filter_mode = spec["filter_mode"]
    args.aggregation_mode = spec["aggregation_mode"]

    device = _select_device(args.device)
    set_seed(args.seed, deterministic=args.deterministic, cudnn_benchmark=args.cudnn_benchmark)
    if device.type == "cuda" and args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)

    if getattr(args, "reference_local_ep", 0) <= 0:
        args.reference_local_ep = int(args.local_ep)
    args.reference_local_ep_resolved = int(args.reference_local_ep)
    if getattr(args, "reference_steps", 0) <= 0 and getattr(args, "local_steps", 0) > 0:
        args.reference_steps = int(args.local_steps)
    args.reference_steps_resolved = int(getattr(args, "reference_steps", 0))

    bundle = prepare_data(args)
    args.num_classes = bundle.num_classes
    reference_dataset, reference_info = build_reference_dataset(bundle, args)

    model_factory = build_model_factory(args.dataset, args.model, bundle.num_classes)
    global_model = model_factory().to(device)
    client_workspace_model = model_factory().to(device)
    # Preserve the exact model-construction order of the completed D0 runner.
    # The oracle workspace is unused here, but constructing it keeps paired RNG
    # state identical before the reference workspace is created.
    _oracle_workspace_model = model_factory().to(device)
    reference_workspace_model = model_factory().to(device)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    model_init_sha256 = _hash_state(global_state)
    client_partition_sha256 = _hash_client_partition(bundle.client_train_groups)
    reference_dataset_sha256 = _hash_reference_info(reference_info)
    vectorizer = StateVectorizer(global_state)

    rng = np.random.default_rng(args.seed)
    malicious_clients = _select_malicious_clients(args, bundle, rng)
    attack_mapping = {str(c): int(bundle.num_classes - 1 - c) for c in range(bundle.num_classes)} if args.attack_type == "targeted_label_flip" else {}

    run_name = args.run_name or f"{variant_code}_{spec['variant']}_{spec['reference_condition']}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    config = dict(vars(args))
    config.update({
        "variant_code": variant_code,
        "variant": spec["variant"],
        "reference_condition": spec["reference_condition"],
        "model_init_sha256": model_init_sha256,
        "client_partition_sha256": client_partition_sha256,
        "reference_dataset_sha256": reference_dataset_sha256,
        "malicious_clients": sorted(malicious_clients),
        "attack_mapping": attack_mapping,
        "ablation_isolation_note": "Only the requested variant switch differs; core prfl/*.py files are not modified.",
    })
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False, default=_json_safe)
    with open(run_dir / "reference_info.json", "w", encoding="utf-8") as f:
        json.dump(reference_info, f, indent=2, ensure_ascii=False, default=_json_safe)
    with open(run_dir / "malicious_clients.json", "w", encoding="utf-8") as f:
        json.dump({"clients": sorted(malicious_clients), "attack_mapping": attack_mapping}, f, indent=2)
    with open(run_dir / "runtime_info.json", "w", encoding="utf-8") as f:
        json.dump(_runtime_info(device), f, indent=2, default=_json_safe)
    _client_distribution_frame(bundle, malicious_clients).to_csv(run_dir / "client_class_distribution.csv", index=False)

    rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    equivalence_rows: list[dict[str, Any]] = []
    pin_memory = bool(args.pin_memory and device.type == "cuda")

    for round_id in range(args.epochs):
        _sync(device)
        round_start = time.perf_counter()
        participant_count = max(1, int(round(args.frac * args.num_users)))
        participants = rng.choice(args.num_users, participant_count, replace=False).astype(int)
        malicious_flags = np.asarray([int(i) in malicious_clients for i in participants], dtype=bool)

        if spec["guide_mode"] == "robust":
            guide, _, reference_time = _compute_robust_reference(
                args, model_factory, global_state, vectorizer, reference_dataset, device, reference_workspace_model, round_id
            )
        elif spec["guide_mode"] == "naive_full_reference":
            guide, _, reference_time = _compute_naive_reference(
                args, model_factory, global_state, vectorizer, reference_dataset, device, reference_workspace_model, round_id
            )
        else:
            raise ValueError(f"Unsupported guide_mode {spec['guide_mode']}")

        updates: list[torch.Tensor] = []
        client_train_time = 0.0
        for client in participants:
            client = int(client)
            client_seed = args.seed * 100000 + round_id * 1000 + client
            update, elapsed = train_client_update(
                model_factory,
                global_state,
                vectorizer,
                bundle.train_dataset,
                bundle.client_train_groups[client],
                device=device,
                batch_size=args.local_bs,
                local_epochs=args.local_ep,
                lr=args.lr,
                momentum=args.momentum,
                seed=client_seed,
                malicious=client in malicious_clients,
                attack_type=args.attack_type,
                attack_scale=args.attack_scale,
                num_classes=bundle.num_classes,
                class_weights=None,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                use_amp=args.amp,
                workspace_model=client_workspace_model,
                max_steps=getattr(args, "local_steps", 0),
            )
            updates.append(update)
            client_train_time += elapsed
        update_matrix = torch.stack(updates)

        selected_count = args.selected_count if args.selected_count > 0 else int(math.floor(args.selected_ratio * participant_count))
        selected_count = max(1, min(selected_count, participant_count))
        malicious_estimate = int(math.floor(args.malicious_fraction * participant_count))

        _sync(device)
        aggregation_start = time.perf_counter()
        if spec["filter_mode"] == "all_clients":
            # A1: k-SGQ is truly bypassed.  Every participant enters the same
            # downstream mean aggregation abstraction used by the utility runner.
            result = aggregate_updates(
                "prfl_all", update_matrix, guide, participant_count, malicious_estimate, args.trim_ratio, args.seed + round_id
            )
            applied_update = result.update
            secure_update = result.update
            plaintext_update = result.update
        else:
            secure_result = aggregate_updates(
                "prfl", update_matrix, guide, selected_count, malicious_estimate, args.trim_ratio, args.seed + round_id
            )
            result = secure_result
            selected_tensor = torch.as_tensor(result.selected_positions, device=device, dtype=torch.long)
            plaintext_update = update_matrix[selected_tensor].mean(dim=0)
            secure_update = secure_result.update
            if spec["aggregation_mode"] == "plaintext_selected_mean":
                # A3 changes ONLY the last aggregation realization.  Selection is
                # still the current PRFL k-SGQ result and the same selected updates
                # are averaged in plaintext.
                applied_update = plaintext_update
            else:
                applied_update = secure_update

        _sync(device)
        aggregation_time = time.perf_counter() - aggregation_start

        selected_clients = participants[result.selected_positions]
        benign_participants = int((~malicious_flags).sum())
        malicious_participants = int(malicious_flags.sum())
        selected_malicious = int(sum(int(c) in malicious_clients for c in selected_clients))
        selected_benign = int(len(selected_clients) - selected_malicious)
        brr = 0.0 if benign_participants == 0 else 1.0 - selected_benign / benign_participants
        mar = 0.0 if malicious_participants == 0 else selected_malicious / malicious_participants

        if variant_code == "A3":
            diff = secure_update - plaintext_update
            equivalence_rows.append({
                "round": round_id + 1,
                "secure_plain_l2_error": float(torch.norm(diff).item()),
                "secure_plain_max_abs_error": float(torch.max(torch.abs(diff)).item()) if diff.numel() else 0.0,
                "selected_ids": json.dumps([int(x) for x in selected_clients.tolist()]),
            })

        global_state = vectorizer.apply_update(global_state, applied_update)
        global_model.load_state_dict(global_state, strict=True)
        evaluation = evaluate_model(
            global_model,
            bundle.test_dataset,
            device,
            args.eval_batch_size,
            bundle.num_classes,
            args.attack_type,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )
        _sync(device)

        guide_norm = float(guide.norm().item())
        row = {
            "round": round_id + 1,
            "accuracy": evaluation.accuracy,
            "asr": evaluation.asr,
            "macro_f1": evaluation.macro_f1,
            "selected_benign": selected_benign,
            "selected_malicious": selected_malicious,
            "benign_participants": benign_participants,
            "malicious_participants": malicious_participants,
            "brr": brr,
            "mar": mar,
            "reference_gradient_norm": guide_norm,
            "participants": participant_count,
            "selected": len(selected_clients),
            "reference_time_s": reference_time,
            "client_train_time_s": client_train_time,
            "aggregation_time_s": aggregation_time,
            "round_time_s": time.perf_counter() - round_start,
        }
        rows.append(row)
        selection_rows.append({
            "round": round_id + 1,
            "participant_ids": json.dumps([int(x) for x in participants.tolist()]),
            "selected_ids": json.dumps([int(x) for x in selected_clients.tolist()]),
            "selected_ids_sorted": json.dumps(sorted(int(x) for x in selected_clients.tolist())),
            "benign_selected_count": selected_benign,
            "malicious_selected_count": selected_malicious,
            "benign_participant_count": benign_participants,
            "malicious_participant_count": malicious_participants,
            "brr": brr,
            "mar": mar,
        })

        print(
            f"[{variant_code} seed={args.seed}] round {round_id + 1:03d}: "
            f"acc={evaluation.accuracy:.4f} ASR={evaluation.asr:.4f} "
            f"BRR={brr:.4f} MAR={mar:.4f} selMal={selected_malicious}/{len(selected_clients)} "
            f"refNorm={guide_norm:.4f} time={row['round_time_s']:.2f}s",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(run_dir / "per_round_metrics.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(run_dir / "selection_log.csv", index=False)
    eq_columns = ["round", "secure_plain_l2_error", "secure_plain_max_abs_error", "selected_ids"]
    pd.DataFrame(equivalence_rows, columns=eq_columns).to_csv(run_dir / "aggregate_equivalence.csv", index=False)

    tail = _tail_summary(rows, args.summary_tail_rounds)
    unstable = bool((tail["MAR"] >= 50.0) or (tail["Acc"] < 50.0))
    summary_row = {
        "variant_code": variant_code,
        "variant": spec["variant"],
        "reference_condition": spec["reference_condition"],
        "seed": int(args.seed),
        "Acc": tail["Acc"],
        "ASR": tail["ASR"],
        "BRR": tail["BRR"],
        "MAR": tail["MAR"],
        "reference_gradient_norm": tail["reference_gradient_norm"],
        "tail_rounds": tail["tail_rounds"],
        "unstable_flag": unstable,
        "model_init_sha256": model_init_sha256,
        "client_partition_sha256": client_partition_sha256,
        "reference_dataset_sha256": reference_dataset_sha256,
        "malicious_clients": json.dumps(sorted(malicious_clients)),
        "run_dir": str(run_dir),
    }
    pd.DataFrame([summary_row]).to_csv(run_dir / "per_run_summary.csv", index=False)
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_row, f, indent=2, default=_json_safe)
    return run_dir
