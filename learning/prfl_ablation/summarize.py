from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EXPECTED_TABLE_XI = {"Acc": 98.45, "ASR": 0.24, "BRR": 0.0, "MAR": 0.0}
FINAL_ORDER = [
    ("A0", "full_prfl", "nominal"),
    ("A1", "no_ksgq", "nominal"),
    ("A2", "naive_reference", "nominal"),
    ("A3", "plaintext_aggregation", "nominal"),
    ("B0", "full_prfl_imbalance20", "imbalance20"),
    ("B1", "naive_reference_imbalance20", "imbalance20"),
]


def _tail_from_rounds(df: pd.DataFrame, tail_rounds: int = 10) -> dict[str, float]:
    tail = df.tail(max(1, min(tail_rounds, len(df))))
    return {
        "Acc": 100.0 * float(tail["accuracy"].mean()),
        "ASR": 100.0 * float(tail["asr"].mean()),
        "BRR": 100.0 * float(tail["brr"].mean()),
        "MAR": 100.0 * float(tail["mar"].mean()),
        "reference_gradient_norm": float(tail["guide_norm"].mean()) if "guide_norm" in tail else float("nan"),
    }


def materialize_b0(d0_results: str | Path, output_dir: str | Path, tail_rounds: int = 10) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(d0_results)
    if not (root / "runs").is_dir():
        raise FileNotFoundError(f"Expected D0 study runs under {root}")
    run_out_root = out / "runs"
    run_out_root.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    for seed in range(1, 6):
        src = root / "runs" / f"d0main_imb20_seed{seed}"
        if not src.is_dir():
            raise FileNotFoundError(f"Required B0 source run missing: {src}")
        dst = run_out_root / f"B0_full_prfl_imbalance20_seed{seed}"
        dst.mkdir(parents=True, exist_ok=True)
        config = json.loads((src / "config.json").read_text(encoding="utf-8"))
        ref = json.loads((src / "reference_info.json").read_text(encoding="utf-8"))
        malicious = json.loads((src / "malicious_clients.json").read_text(encoding="utf-8"))
        config.update({
            "variant_code": "B0",
            "variant": "full_prfl_imbalance20",
            "reference_condition": "imbalance20",
            "reused_from_existing_d0_sensitivity": True,
            "source_run_dir": str(src),
            "source_results_root": str(root),
        })
        (dst / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        shutil.copy2(src / "reference_info.json", dst / "reference_info.json")
        shutil.copy2(src / "malicious_clients.json", dst / "malicious_clients.json")
        for optional in ["client_class_distribution.csv", "runtime_info.json"]:
            if (src / optional).exists():
                shutil.copy2(src / optional, dst / optional)

        rounds = pd.read_csv(src / "round_metrics.csv")
        standardized = rounds.copy()
        if "guide_norm" in standardized.columns and "reference_gradient_norm" not in standardized.columns:
            standardized["reference_gradient_norm"] = standardized["guide_norm"]
        standardized.to_csv(dst / "per_round_metrics.csv", index=False)

        clients = pd.read_csv(src / "client_round_metrics.csv")
        sel_rows: list[dict[str, Any]] = []
        for round_id, group in clients.groupby("round", sort=True):
            selected = group[group["selected"].astype(bool)]
            participants = group
            selected_ids = [int(x) for x in selected["client"].tolist()]
            mal_selected = int(selected["malicious"].astype(bool).sum())
            ben_selected = int(len(selected) - mal_selected)
            mal_part = int(participants["malicious"].astype(bool).sum())
            ben_part = int(len(participants) - mal_part)
            brr = 0.0 if ben_part == 0 else 1.0 - ben_selected / ben_part
            mar = 0.0 if mal_part == 0 else mal_selected / mal_part
            sel_rows.append({
                "round": int(round_id),
                "participant_ids": json.dumps([int(x) for x in participants["client"].tolist()]),
                "selected_ids": json.dumps(selected_ids),
                "selected_ids_sorted": json.dumps(sorted(selected_ids)),
                "benign_selected_count": ben_selected,
                "malicious_selected_count": mal_selected,
                "benign_participant_count": ben_part,
                "malicious_participant_count": mal_part,
                "brr": brr,
                "mar": mar,
            })
        pd.DataFrame(sel_rows).to_csv(dst / "selection_log.csv", index=False)
        pd.DataFrame(columns=["round", "secure_plain_l2_error", "secure_plain_max_abs_error", "selected_ids"]).to_csv(dst / "aggregate_equivalence.csv", index=False)

        tail = _tail_from_rounds(rounds, tail_rounds)
        unstable = bool((tail["MAR"] >= 50.0) or (tail["Acc"] < 50.0))
        summary = {
            "variant_code": "B0",
            "variant": "full_prfl_imbalance20",
            "reference_condition": "imbalance20",
            "seed": seed,
            **tail,
            "tail_rounds": tail_rounds,
            "unstable_flag": unstable,
            "model_init_sha256": "not_recorded_in_source; deterministic reconstruction via same seed/config is required for B1 pairing",
            "client_partition_sha256": "not_recorded_in_source; deterministic reconstruction via same partition_seed/config is required for B1 pairing",
            "reference_dataset_sha256": "source_reference_info_preserved",
            "malicious_clients": json.dumps(malicious.get("clients", [])),
            "run_dir": str(dst),
            "source_run_dir": str(src),
        }
        pd.DataFrame([summary]).to_csv(dst / "per_run_summary.csv", index=False)
        (dst / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        created.append(dst)
    return created


def collect_run_summaries(output_dir: str | Path) -> pd.DataFrame:
    root = Path(output_dir) / "runs"
    frames: list[pd.DataFrame] = []
    if root.exists():
        for path in sorted(root.glob("*/per_run_summary.csv")):
            df = pd.read_csv(path)
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    all_runs = pd.concat(frames, ignore_index=True)
    all_runs = all_runs.sort_values(["variant_code", "seed"]).reset_index(drop=True)
    all_runs.to_csv(Path(output_dir) / "per_run_summary.csv", index=False)
    return all_runs


def build_final_table(output_dir: str | Path, all_runs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for code, variant, condition in FINAL_ORDER:
        group = all_runs[(all_runs["variant_code"] == code) & (all_runs["reference_condition"] == condition)]
        if group.empty:
            continue
        rows.append({
            "variant": variant,
            "reference_condition": condition,
            "Acc": float(group["Acc"].mean()),
            "ASR": float(group["ASR"].mean()),
            "BRR": float(group["BRR"].mean()),
            "MAR": float(group["MAR"].mean()),
            "seed_count": int(group["seed"].nunique()),
            "unstable_seed_count": int(group["unstable_flag"].astype(str).str.lower().isin(["true", "1"]).sum()),
        })
    table = pd.DataFrame(rows)
    table.to_csv(Path(output_dir) / "final_ablation_table.csv", index=False)
    return table


def _load_selection(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "selection_log.csv")


def _load_config(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))


def validate(output_dir: str | Path, all_runs: pd.DataFrame, table: pd.DataFrame, aggregate_tol: float = 1e-7) -> dict[str, Any]:
    out = Path(output_dir)
    runs_root = out / "runs"
    report: dict[str, Any] = {"status": "PASS", "checks": {}, "unstable_runs": []}

    # 1. A0 reproduction of Table XI nominal.
    a0 = table[table["variant"] == "full_prfl"]
    if len(a0) == 1 and int(a0.iloc[0]["seed_count"]) == 5:
        row = a0.iloc[0]
        deltas = {k: float(row[k] - EXPECTED_TABLE_XI[k]) for k in EXPECTED_TABLE_XI}
        ok = abs(deltas["Acc"]) <= 0.10 and abs(deltas["ASR"]) <= 0.10 and abs(deltas["BRR"]) <= 0.10 and abs(deltas["MAR"]) <= 0.10
        report["checks"]["A0_reproduces_Table_XI_nominal"] = {"pass": ok, "observed": {k: float(row[k]) for k in EXPECTED_TABLE_XI}, "expected_approx": EXPECTED_TABLE_XI, "delta_percentage_points": deltas}
    else:
        report["checks"]["A0_reproduces_Table_XI_nominal"] = {"pass": False, "reason": "A0 five-seed results incomplete"}

    # 2. A1 truly disables filtering.
    a1_pass = True
    a1_details: list[dict[str, Any]] = []
    for seed in range(1, 6):
        rd = runs_root / f"A1_no_ksgq_nominal_seed{seed}"
        if not rd.exists():
            a1_pass = False
            a1_details.append({"seed": seed, "pass": False, "reason": "missing"})
            continue
        sel = _load_selection(rd)
        ok = bool((sel["benign_selected_count"] == sel["benign_participant_count"]).all() and (sel["malicious_selected_count"] == sel["malicious_participant_count"]).all())
        a1_pass &= ok
        a1_details.append({"seed": seed, "pass": ok, "rounds": len(sel)})
    report["checks"]["A1_no_filtering"] = {"pass": a1_pass, "details": a1_details}

    # 3. A2 changes only reference estimator relative to A0 paired inputs.
    a2_pass = True
    a2_details: list[dict[str, Any]] = []
    pair_keys = ["seed", "partition_seed", "reference_seed", "selected_count", "malicious_fraction", "attack_type", "local_ep", "local_bs", "lr", "epochs", "reference_size", "reference_pool_size"]
    for seed in range(1, 6):
        a0d = runs_root / f"A0_full_prfl_nominal_seed{seed}"
        a2d = runs_root / f"A2_naive_reference_nominal_seed{seed}"
        if not a0d.exists() or not a2d.exists():
            a2_pass = False
            a2_details.append({"seed": seed, "pass": False, "reason": "missing pair"})
            continue
        c0, c2 = _load_config(a0d), _load_config(a2d)
        same_fixed = all(c0.get(k) == c2.get(k) for k in pair_keys)
        same_fingerprints = all(c0.get(k) == c2.get(k) for k in ["model_init_sha256", "client_partition_sha256", "reference_dataset_sha256", "malicious_clients", "attack_mapping"])
        only_estimator = (c0.get("guide_mode") == "robust" and c2.get("guide_mode") == "naive_full_reference" and c0.get("filter_mode") == c2.get("filter_mode") == "ksgq_topk" and c0.get("aggregation_mode") == c2.get("aggregation_mode"))
        ok = same_fixed and same_fingerprints and only_estimator
        a2_pass &= ok
        a2_details.append({"seed": seed, "pass": ok, "same_fixed": same_fixed, "same_pairing_fingerprints": same_fingerprints, "only_guide_mode_changed": only_estimator})
    report["checks"]["A2_only_guiding_estimator_changed"] = {"pass": a2_pass, "details": a2_details}

    # 4/5. A3 selected sets equal A0 and secure/plain arithmetic difference is tiny.
    a3_sel_pass = True
    a3_eq_pass = True
    a3_details: list[dict[str, Any]] = []
    max_l2 = 0.0
    max_abs = 0.0
    for seed in range(1, 6):
        a0d = runs_root / f"A0_full_prfl_nominal_seed{seed}"
        a3d = runs_root / f"A3_plaintext_aggregation_nominal_seed{seed}"
        if not a0d.exists() or not a3d.exists():
            a3_sel_pass = False
            a3_eq_pass = False
            a3_details.append({"seed": seed, "pass": False, "reason": "missing pair"})
            continue
        s0 = _load_selection(a0d)
        s3 = _load_selection(a3d)
        same = len(s0) == len(s3) and s0["selected_ids_sorted"].astype(str).tolist() == s3["selected_ids_sorted"].astype(str).tolist()
        eq = pd.read_csv(a3d / "aggregate_equivalence.csv")
        seed_l2 = float(eq["secure_plain_l2_error"].max()) if len(eq) else float("inf")
        seed_abs = float(eq["secure_plain_max_abs_error"].max()) if len(eq) else float("inf")
        max_l2 = max(max_l2, seed_l2)
        max_abs = max(max_abs, seed_abs)
        eq_ok = seed_l2 <= aggregate_tol and seed_abs <= aggregate_tol
        a3_sel_pass &= same
        a3_eq_pass &= eq_ok
        a3_details.append({"seed": seed, "selected_set_match": same, "max_l2": seed_l2, "max_abs": seed_abs, "equivalence_pass": eq_ok})
    report["checks"]["A3_selected_sets_match_A0"] = {"pass": a3_sel_pass, "details": a3_details}
    report["checks"]["A3_secure_plain_aggregate_equivalence"] = {"pass": a3_eq_pass, "tolerance": aggregate_tol, "max_l2": max_l2, "max_abs": max_abs}

    # B0/B1 basic paired config/source checks.  Exact B0 partition hashes were not
    # stored by the old D0 runner, so we verify deterministic seeds/config plus D0
    # selected-base indices from reference_info and exact malicious identities.
    b_pass = True
    b_details: list[dict[str, Any]] = []
    for seed in range(1, 6):
        b0d = runs_root / f"B0_full_prfl_imbalance20_seed{seed}"
        # b1d = runs_root / f"B1_naive_reference_imbalance20_seed{seed}"
        b1d = runs_root / f"B1_naive_reference_imbalance20_imbalance20_seed{seed}"
        if not b0d.exists() or not b1d.exists():
            b_pass = False
            b_details.append({"seed": seed, "pass": False, "reason": "missing pair"})
            continue
        c0, c1 = _load_config(b0d), _load_config(b1d)
        r0 = json.loads((b0d / "reference_info.json").read_text(encoding="utf-8"))
        r1 = json.loads((b1d / "reference_info.json").read_text(encoding="utf-8"))
        m0 = json.loads((b0d / "malicious_clients.json").read_text(encoding="utf-8")).get("clients", [])
        m1 = json.loads((b1d / "malicious_clients.json").read_text(encoding="utf-8")).get("clients", [])
        same_seed_config = all(c0.get(k) == c1.get(k) for k in ["seed", "partition_seed", "reference_seed", "attack_type", "malicious_fraction", "selected_count", "local_ep", "local_bs", "lr", "epochs"])
        same_d0 = r0.get("selected_base_indices") == r1.get("selected_base_indices") and r0.get("effective_class_counts") == r1.get("effective_class_counts")
        same_malicious = sorted(m0) == sorted(m1)
        ok = same_seed_config and same_d0 and same_malicious
        b_pass &= ok
        b_details.append({"seed": seed, "pass": ok, "same_seed_and_training_config": same_seed_config, "same_D0_base_indices_and_counts": same_d0, "same_malicious_clients": same_malicious})
    report["checks"]["B0_B1_paired_inputs"] = {"pass": b_pass, "details": b_details, "note": "B0 old logs did not store model/partition hashes; pairing is verified via deterministic seed/config plus exact D0 indices and malicious IDs."}

    if not all_runs.empty:
        unstable_mask = all_runs["unstable_flag"].astype(str).str.lower().isin(["true", "1"])
        report["unstable_runs"] = all_runs.loc[unstable_mask, ["variant_code", "variant", "reference_condition", "seed", "Acc", "ASR", "BRR", "MAR"]].to_dict("records")
        report["checks"]["failed_or_unstable_trials_retained"] = {
            "pass": True,
            "count": len(report["unstable_runs"]),
            "rule": "audit flag only: tail MAR >= 50% or tail Acc < 50%; flagged trials remain in all averages and are never deleted",
        }

    required_codes = {"A0", "A1", "A2", "A3", "B0", "B1"}
    present_codes = set(all_runs["variant_code"].astype(str).unique()) if not all_runs.empty else set()
    complete_five_seed = all(
        int(all_runs[all_runs["variant_code"].astype(str) == code]["seed"].nunique()) == 5
        for code in required_codes
    ) if required_codes.issubset(present_codes) else False
    if not complete_five_seed:
        report["status"] = "INCOMPLETE"
    else:
        for check in report["checks"].values():
            if isinstance(check, dict) and check.get("pass") is False:
                report["status"] = "FAIL"
                break
    (out / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"Component ablation validation: {report['status']}", ""]
    for name, detail in report["checks"].items():
        lines.append(f"{name}: {'PASS' if detail.get('pass') else 'FAIL'}")
    lines.append("")
    lines.append(f"Retained unstable runs: {len(report.get('unstable_runs', []))}")
    (out / "validation_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def summarize(output_dir: str | Path, d0_results: str | Path | None = None, tail_rounds: int = 10) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if d0_results is not None:
        materialize_b0(d0_results, out, tail_rounds=tail_rounds)
    all_runs = collect_run_summaries(out)
    table = build_final_table(out, all_runs) if not all_runs.empty else pd.DataFrame()
    report = validate(out, all_runs, table) if not all_runs.empty else {"status": "INCOMPLETE", "checks": {}}
    return all_runs, table, report
