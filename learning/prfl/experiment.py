from __future__ import annotations

import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .aggregators import aggregate_updates
from .data import build_reference_dataset, prepare_data
from .metrics import evaluate_client_holdouts, evaluate_model
from .models import build_model_factory
from .state import StateVectorizer
from .training import compute_reference_update, set_seed, train_client_update


REFERENCE_METHODS = {
    "fltrust",
    "prfl",
    "prfl_all",
    "prfl_plain_score",
    "prfl_nosa",
    "prfl_random_guide",
    "prfl_biased_guide",
}


def _json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "A CUDA device was requested, but torch.cuda.is_available() is False. "
            "Check whether the current PyTorch installation includes CUDA support."
        )
    return device


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _runtime_info(device: torch.device) -> dict:
    info = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "selected_device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_gb": props.total_memory / (1024 ** 3),
                "gpu_capability": f"{props.major}.{props.minor}",
            }
        )
    return info


def _select_malicious_clients(args, bundle, rng: np.random.Generator) -> set[int]:
    malicious_count = int(round(args.malicious_fraction * args.num_users))
    if malicious_count <= 0:
        return set()
    if malicious_count >= args.num_users:
        raise ValueError("malicious_fraction leaves no benign clients")

    mode = getattr(args, "malicious_selection", "random")
    if mode == "random":
        return set(rng.choice(args.num_users, malicious_count, replace=False).astype(int).tolist())

    if mode != "stratified_by_class":
        raise ValueError(f"Unsupported malicious selection mode: {mode}")

    # For the severe one-class-per-client stress test, preserve at least one
    # benign client for every represented dominant class whenever possible.
    by_class: dict[int, list[int]] = {}
    for client in range(args.num_users):
        c = int(bundle.client_dominant_class[client])
        by_class.setdefault(c, []).append(client)
    for clients in by_class.values():
        rng.shuffle(clients)

    capacities = {c: max(0, len(clients) - 1) for c, clients in by_class.items()}
    if sum(capacities.values()) < malicious_count:
        details = {int(c): len(v) for c, v in by_class.items()}
        raise ValueError(
            "stratified_by_class cannot select the requested number of malicious clients while "
            f"preserving one benign client per dominant class. class sizes={details}, "
            f"requested malicious_count={malicious_count}. Use more clients (e.g., n=20 for a 10-class shard test)."
        )

    chosen: list[int] = []
    class_order = list(by_class.keys())
    rng.shuffle(class_order)
    offsets = {c: 0 for c in class_order}
    while len(chosen) < malicious_count:
        progress = False
        for c in class_order:
            if len(chosen) >= malicious_count:
                break
            if offsets[c] < capacities[c]:
                chosen.append(int(by_class[c][offsets[c]]))
                offsets[c] += 1
                progress = True
        if not progress:
            break
    if len(chosen) != malicious_count:
        raise RuntimeError("Failed to construct stratified malicious-client assignment")
    return set(chosen)


def _client_distribution_frame(bundle, malicious_clients: set[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for client, counts in bundle.client_class_counts.items():
        row = {
            "client": int(client),
            "malicious": int(client) in malicious_clients,
            "dominant_class": int(bundle.client_dominant_class[client]),
            "train_samples": int(sum(counts)),
        }
        for c, count in enumerate(counts):
            row[f"class_{c}"] = int(count)
        rows.append(row)
    return pd.DataFrame(rows)


def _class_coverage(clients: list[int] | np.ndarray, bundle) -> float:
    if len(clients) == 0:
        return 0.0
    present = np.zeros(bundle.num_classes, dtype=bool)
    for client in clients:
        counts = np.asarray(bundle.client_class_counts[int(client)], dtype=int)
        present |= counts > 0
    return float(present.mean())


def _safe_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def run_experiment(args) -> Path:
    device = _select_device(args.device)
    set_seed(args.seed, deterministic=args.deterministic, cudnn_benchmark=args.cudnn_benchmark)
    if device.type == "cuda" and args.matmul_precision:
        torch.set_float32_matmul_precision(args.matmul_precision)

    # Align the reference optimization horizon with client local training unless
    # the user deliberately overrides it. This matches Algorithm 1's common R_l.
    if getattr(args, "reference_local_ep", 0) <= 0:
        args.reference_local_ep = int(args.local_ep)
    args.reference_local_ep_resolved = int(args.reference_local_ep)
    if getattr(args, "reference_steps", 0) <= 0 and getattr(args, "local_steps", 0) > 0:
        args.reference_steps = int(args.local_steps)
    args.reference_steps_resolved = int(getattr(args, "reference_steps", 0))

    runtime_info = _runtime_info(device)
    print("=" * 72)
    print(f"PyTorch version : {runtime_info['pytorch']}")
    print(f"CUDA available  : {runtime_info['cuda_available']}")
    print(f"Selected device : {runtime_info['selected_device']}")
    if device.type == "cuda":
        print(f"GPU             : {runtime_info['gpu_name']}")
        print(f"CUDA/cuDNN      : {runtime_info['torch_cuda_version']} / {runtime_info['cudnn_version']}")
        print(f"AMP             : {bool(args.amp)}")
        print(f"Pinned memory   : {bool(args.pin_memory)}")
    else:
        print("WARNING: training is running on CPU. Use --device cuda with a CUDA-enabled PyTorch build.")
    print("=" * 72)

    bundle = prepare_data(args)
    args.num_classes = bundle.num_classes
    reference_dataset, reference_info = build_reference_dataset(bundle, args)

    model_factory = build_model_factory(args.dataset, args.model, bundle.num_classes)
    global_model = model_factory().to(device)
    client_workspace_model = model_factory().to(device)
    oracle_workspace_model = model_factory().to(device)
    reference_workspace_model = model_factory().to(device)
    global_state = {k: v.detach().clone() for k, v in global_model.state_dict().items()}
    vectorizer = StateVectorizer(global_state)

    run_name = args.run_name or f"{args.method}_{args.dataset}_{args.partition}_{args.attack_type}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    malicious_clients = _select_malicious_clients(args, bundle, rng)

    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False, default=_json_safe)
    with open(run_dir / "reference_info.json", "w", encoding="utf-8") as f:
        json.dump(reference_info, f, indent=2, ensure_ascii=False)
    with open(run_dir / "runtime_info.json", "w", encoding="utf-8") as f:
        json.dump(runtime_info, f, indent=2, ensure_ascii=False)
    _client_distribution_frame(bundle, malicious_clients).to_csv(run_dir / "client_class_distribution.csv", index=False)
    with open(run_dir / "malicious_clients.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": getattr(args, "malicious_selection", "random"),
                "clients": sorted(int(x) for x in malicious_clients),
                "dominant_classes": {str(i): int(bundle.client_dominant_class[i]) for i in sorted(malicious_clients)},
            },
            f,
            indent=2,
        )

    participation_count = np.zeros(args.num_users, dtype=np.int64)
    selection_count = np.zeros(args.num_users, dtype=np.int64)
    rows: list[dict] = []
    client_rows: list[dict] = []
    pin_memory = bool(args.pin_memory and device.type == "cuda")

    for round_id in range(args.epochs):
        _sync(device)
        round_start = time.perf_counter()
        participant_count = max(1, int(round(args.frac * args.num_users)))
        participants = rng.choice(args.num_users, participant_count, replace=False).astype(int)
        malicious_flags = np.asarray([int(i) in malicious_clients for i in participants], dtype=bool)
        for client in participants:
            participation_count[int(client)] += 1

        guide = None
        reference_time = 0.0
        if args.method in REFERENCE_METHODS:
            guide, _, reference_time = compute_reference_update(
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
                num_classes=bundle.num_classes,
                num_minibatches=args.reference_minibatches,
                estimator=args.reference_estimator,
                clip_norm=args.reference_clip_norm,
                gm_iterations=args.geometric_median_iterations,
                class_balanced=args.reference_class_balanced,
                batching=getattr(args, "reference_batching", "stratified"),
                num_workers=args.num_workers,
                pin_memory=pin_memory,
                use_amp=args.amp,
                workspace_model=reference_workspace_model,
                max_steps=args.reference_steps_resolved,
            )
            if args.method == "prfl_random_guide":
                gen = torch.Generator(device=device).manual_seed(args.seed + round_id * 10007)
                random_guide = torch.randn(guide.shape, generator=gen, device=device)
                guide = random_guide * (guide.norm() / random_guide.norm().clamp_min(1e-12))

        updates: list[torch.Tensor] = []
        clean_oracle_updates: list[torch.Tensor] = []
        client_train_time = 0.0
        oracle_extra_time = 0.0
        for client in participants:
            client = int(client)
            client_seed = args.seed * 100000 + round_id * 1000 + client
            is_malicious = client in malicious_clients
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
                malicious=is_malicious,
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

            if getattr(args, "oracle_clean_metrics", False):
                if not is_malicious:
                    clean_update = update.detach().clone()
                elif args.attack_type == "sign_flip" and abs(float(args.attack_scale)) > 1e-12:
                    clean_update = (-update / float(args.attack_scale)).detach().clone()
                else:
                    clean_update, oracle_elapsed = train_client_update(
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
                        malicious=False,
                        attack_type="none",
                        attack_scale=1.0,
                        num_classes=bundle.num_classes,
                        class_weights=None,
                        num_workers=args.num_workers,
                        pin_memory=pin_memory,
                        use_amp=args.amp,
                        workspace_model=oracle_workspace_model,
                        max_steps=getattr(args, "local_steps", 0),
                    )
                    oracle_extra_time += oracle_elapsed
                clean_oracle_updates.append(clean_update)

        update_matrix = torch.stack(updates)
        clean_matrix = torch.stack(clean_oracle_updates) if clean_oracle_updates else None

        selected_count = args.selected_count if args.selected_count > 0 else int(math.floor(args.selected_ratio * participant_count))
        selected_count = max(1, min(selected_count, participant_count))
        if args.method.startswith("prfl") and selected_count < args.tau_c:
            raise ValueError(f"selected_count={selected_count} must be >= tau_c={args.tau_c}")
        malicious_estimate = int(math.floor(args.malicious_fraction * participant_count))

        _sync(device)
        aggregation_start = time.perf_counter()
        result = aggregate_updates(
            args.method,
            update_matrix,
            guide,
            selected_count,
            malicious_estimate,
            args.trim_ratio,
            args.seed + round_id,
        )
        _sync(device)
        aggregation_time = time.perf_counter() - aggregation_start
        selected_clients = participants[result.selected_positions]
        selected_set_agreement = float("nan")
        if args.method in {"prfl", "prfl_plain_score", "prfl_nosa", "prfl_biased_guide", "prfl_random_guide"} and guide is not None:
            plaintext_positions = torch.argsort(torch.sum((update_matrix - guide[None, :]) ** 2, dim=1))[:selected_count].cpu().numpy()
            selected_set_agreement = float(set(plaintext_positions.tolist()) == set(result.selected_positions.tolist()))
        for client in selected_clients:
            selection_count[int(client)] += 1

        # Per-client diagnostics are evaluation-only and never affect selection.
        # They make it possible to detect confounding between client sample count,
        # update norm, reference distance, and selection frequency.
        score_values = result.scores if result.scores is not None else np.full(participant_count, np.nan)
        selected_pos_set = set(int(x) for x in result.selected_positions.tolist())
        update_norm_values = torch.norm(update_matrix, dim=1).detach().cpu().numpy()
        if guide is not None:
            distance_values = torch.norm(update_matrix - guide[None, :], dim=1).detach().cpu().numpy()
        else:
            distance_values = np.full(participant_count, np.nan)
        for pos, client in enumerate(participants):
            client_rows.append({
                "round": round_id + 1,
                "client": int(client),
                "malicious": bool(malicious_flags[pos]),
                "selected": int(pos) in selected_pos_set,
                "train_samples": int(sum(bundle.client_class_counts[int(client)])),
                "dominant_class": int(bundle.client_dominant_class[int(client)]),
                "update_norm": float(update_norm_values[pos]),
                "distance_to_guide": float(distance_values[pos]),
                "score": float(score_values[pos]) if np.isfinite(score_values[pos]) else float("nan"),
            })

        benign_participants = int((~malicious_flags).sum())
        malicious_participants = int(malicious_flags.sum())
        selected_malicious = int(sum(int(c) in malicious_clients for c in selected_clients))
        selected_benign = len(selected_clients) - selected_malicious
        brr = 0.0 if benign_participants == 0 else 1.0 - selected_benign / benign_participants
        mar = 0.0 if malicious_participants == 0 else selected_malicious / malicious_participants
        selected_malicious_fraction = 0.0 if len(selected_clients) == 0 else selected_malicious / len(selected_clients)

        # Evaluation-only diagnostics tying the experiment to Proposition 2 / Theorem 1.
        nan = float("nan")
        guide_norm = float(guide.norm().item()) if guide is not None else nan
        benign_update_norm_mean = nan
        malicious_update_norm_mean = nan
        guide_to_benign_norm_ratio = nan
        reference_error_l2 = nan
        reference_error_normalized = nan
        benign_radius_hat = nan
        malicious_separation_hat = nan
        theoretical_margin_hat = nan
        theoretical_condition_met = nan
        reference_distance_gap = nan
        observed_complete_separation = nan
        gstar_norm = nan

        if benign_participants > 0:
            benign_norms = torch.norm(update_matrix[torch.as_tensor(~malicious_flags, device=device)], dim=1)
            benign_update_norm_mean = float(benign_norms.mean().item())
            if guide is not None:
                guide_to_benign_norm_ratio = guide_norm / max(benign_update_norm_mean, 1e-12)
        if malicious_participants > 0:
            malicious_norms = torch.norm(update_matrix[torch.as_tensor(malicious_flags, device=device)], dim=1)
            malicious_update_norm_mean = float(malicious_norms.mean().item())

        if clean_matrix is not None and guide is not None:
            # Counterfactual clean population update: every participating client is
            # evaluated as if it had followed benign local training. This is only
            # an offline experimental oracle and is never used by PRFL selection.
            gstar = clean_matrix.mean(dim=0)
            gstar_norm = float(gstar.norm().item())
            delta_abs = float(torch.norm(guide - gstar).item())
            reference_error_l2 = delta_abs
            reference_error_normalized = delta_abs / max(gstar_norm, 1e-12)

            benign_mask_t = torch.as_tensor(~malicious_flags, device=device)
            malicious_mask_t = torch.as_tensor(malicious_flags, device=device)
            if benign_participants > 0:
                benign_dist_star = torch.norm(update_matrix[benign_mask_t] - gstar[None, :], dim=1)
                benign_radius_hat = float(benign_dist_star.max().item())
            if malicious_participants > 0:
                malicious_dist_star = torch.norm(update_matrix[malicious_mask_t] - gstar[None, :], dim=1)
                malicious_separation_hat = float(malicious_dist_star.min().item())
            if np.isfinite(benign_radius_hat) and np.isfinite(malicious_separation_hat):
                theoretical_margin_hat = malicious_separation_hat - benign_radius_hat - 2.0 * delta_abs
                theoretical_condition_met = float(theoretical_margin_hat > 0.0)

                benign_dist_guide = torch.norm(update_matrix[benign_mask_t] - guide[None, :], dim=1)
                malicious_dist_guide = torch.norm(update_matrix[malicious_mask_t] - guide[None, :], dim=1)
                reference_distance_gap = float(malicious_dist_guide.min().item() - benign_dist_guide.max().item())
                observed_complete_separation = float(reference_distance_gap > 0.0)

        selected_benign_clients = [int(c) for c in selected_clients if int(c) not in malicious_clients]
        benign_participant_clients = [int(c) for c in participants if int(c) not in malicious_clients]
        selected_benign_class_coverage = _class_coverage(selected_benign_clients, bundle)
        benign_participant_class_coverage = _class_coverage(benign_participant_clients, bundle)

        global_state = vectorizer.apply_update(global_state, result.update)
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

        row = {
            "round": round_id + 1,
            "accuracy": evaluation.accuracy,
            "macro_f1": evaluation.macro_f1,
            "asr": evaluation.asr,
            "brr": brr,
            "mar": mar,
            "selected_malicious_fraction": selected_malicious_fraction,
            "participants": participant_count,
            "malicious_participants": malicious_participants,
            "selected": len(selected_clients),
            "selected_benign": selected_benign,
            "selected_malicious": selected_malicious,
            "selected_set_agreement": selected_set_agreement,
            "selected_benign_class_coverage": selected_benign_class_coverage,
            "benign_participant_class_coverage": benign_participant_class_coverage,
            "guide_norm": guide_norm,
            "benign_update_norm_mean": benign_update_norm_mean,
            "malicious_update_norm_mean": malicious_update_norm_mean,
            "guide_to_benign_norm_ratio": guide_to_benign_norm_ratio,
            "gstar_norm": gstar_norm,
            "reference_error_l2": reference_error_l2,
            "reference_error_normalized": reference_error_normalized,
            "benign_radius_hat": benign_radius_hat,
            "malicious_separation_hat": malicious_separation_hat,
            "theoretical_margin_hat": theoretical_margin_hat,
            "theoretical_condition_met": theoretical_condition_met,
            "reference_distance_gap": reference_distance_gap,
            "observed_complete_separation": observed_complete_separation,
            "reference_time_s": reference_time,
            "client_train_time_s": client_train_time,
            "oracle_extra_time_s": oracle_extra_time,
            "aggregation_time_s": aggregation_time,
            "round_time_s": time.perf_counter() - round_start,
            "device": str(device),
        }
        for class_id, recall in enumerate(evaluation.class_recall):
            row[f"recall_class_{class_id}"] = recall
        rows.append(row)

        memory_text = ""
        if device.type == "cuda":
            memory_text = f", gpu_mem={torch.cuda.max_memory_allocated(device) / (1024 ** 2):.0f}MB"
            torch.cuda.reset_peak_memory_stats(device)
        print(
            f"Round {round_id + 1:03d}: acc={evaluation.accuracy:.4f}, ASR={evaluation.asr:.4f}, "
            f"BRR={brr:.4f}, MAR={mar:.4f}, selMal={selected_malicious}/{len(selected_clients)}, "
            f"Delta={reference_error_normalized:.3f}, gap={reference_distance_gap:.3f}, "
            f"guide/norm={guide_to_benign_norm_ratio:.3f}, time={row['round_time_s']:.2f}s{memory_text}"
        )

    global_model.load_state_dict(global_state, strict=True)
    if args.fairness_eval_clients < 0:
        client_accuracies, worst_decile = [], float("nan")
    else:
        client_accuracies, worst_decile = evaluate_client_holdouts(
            global_model,
            bundle.train_eval_dataset,
            bundle.client_eval_groups,
            device,
            args.eval_batch_size,
            args.fairness_eval_clients,
            args.seed,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        )

    frequencies = np.divide(
        selection_count,
        participation_count,
        out=np.zeros_like(selection_count, dtype=float),
        where=participation_count > 0,
    )
    selection_df = pd.DataFrame(
        {
            "client": np.arange(args.num_users),
            "malicious": [i in malicious_clients for i in range(args.num_users)],
            "dominant_class": [bundle.client_dominant_class[i] for i in range(args.num_users)],
            "train_samples": [int(sum(bundle.client_class_counts[i])) for i in range(args.num_users)],
            "participations": participation_count,
            "selections": selection_count,
            "selection_frequency": frequencies,
        }
    )
    selection_df.to_csv(run_dir / "selection_frequency.csv", index=False)
    pd.DataFrame(rows).to_csv(run_dir / "round_metrics.csv", index=False)
    pd.DataFrame(client_rows).to_csv(run_dir / "client_round_metrics.csv", index=False)
    if client_accuracies:
        pd.DataFrame({"client_holdout_accuracy": client_accuracies}).to_csv(run_dir / "client_holdout_accuracy.csv", index=False)

    final = rows[-1]
    finite_sel = selection_df[["train_samples", "selection_frequency"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(finite_sel) >= 2 and finite_sel["train_samples"].std() > 0 and finite_sel["selection_frequency"].std() > 0:
        selection_train_size_corr = float(finite_sel["train_samples"].corr(finite_sel["selection_frequency"]))
    else:
        selection_train_size_corr = float("nan")
    tail_n = max(1, min(int(getattr(args, "summary_tail_rounds", 10)), len(rows)))
    tail = rows[-tail_n:]
    summary = {
        "run_name": run_name,
        "method": args.method,
        "seed": args.seed,
        "dataset": args.dataset,
        "partition": args.partition,
        "dirichlet_alpha": args.dirichlet_alpha,
        "attack_type": args.attack_type,
        "malicious_fraction": args.malicious_fraction,
        "malicious_selection": getattr(args, "malicious_selection", "random"),
        "malicious_clients": sorted(int(x) for x in malicious_clients),
        "reference_info": reference_info,
        "runtime_info": runtime_info,
        "model_vector_dimension": vectorizer.dimension,
        "final_accuracy": final["accuracy"],
        "final_macro_f1": final["macro_f1"],
        "final_asr": final["asr"],
        "final_brr": final["brr"],
        "final_mar": final["mar"],
        "tail_rounds": tail_n,
        "tail_accuracy": _safe_mean([r["accuracy"] for r in tail]),
        "tail_asr": _safe_mean([r["asr"] for r in tail]),
        "mean_brr": _safe_mean([r["brr"] for r in rows]),
        "mean_mar": _safe_mean([r["mar"] for r in rows]),
        "mean_selected_malicious_fraction": _safe_mean([r["selected_malicious_fraction"] for r in rows]),
        "mean_reference_error_l2": _safe_mean([r["reference_error_l2"] for r in rows]),
        "mean_reference_error_normalized": _safe_mean([r["reference_error_normalized"] for r in rows]),
        "mean_benign_radius_hat": _safe_mean([r["benign_radius_hat"] for r in rows]),
        "mean_malicious_separation_hat": _safe_mean([r["malicious_separation_hat"] for r in rows]),
        "mean_theoretical_margin_hat": _safe_mean([r["theoretical_margin_hat"] for r in rows]),
        "theoretical_condition_rate": _safe_mean([r["theoretical_condition_met"] for r in rows]),
        "mean_reference_distance_gap": _safe_mean([r["reference_distance_gap"] for r in rows]),
        "observed_complete_separation_rate": _safe_mean([r["observed_complete_separation"] for r in rows]),
        "mean_guide_to_benign_norm_ratio": _safe_mean([r["guide_to_benign_norm_ratio"] for r in rows]),
        "mean_selected_benign_class_coverage": _safe_mean([r["selected_benign_class_coverage"] for r in rows]),
        "selection_train_size_corr": selection_train_size_corr,
        "local_steps": int(getattr(args, "local_steps", 0)),
        "reference_steps": int(getattr(args, "reference_steps_resolved", 0)),
        "mean_benign_participant_class_coverage": _safe_mean([r["benign_participant_class_coverage"] for r in rows]),
        "worst_decile_client_accuracy": worst_decile,
        "mean_round_time_s": _safe_mean([r["round_time_s"] for r in rows]),
        "mean_reference_time_s": _safe_mean([r["reference_time_s"] for r in rows]),
        "mean_oracle_extra_time_s": _safe_mean([r["oracle_extra_time_s"] for r in rows]),
        "mean_aggregation_time_s": _safe_mean([r["aggregation_time_s"] for r in rows]),
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_json_safe)
    return run_dir
