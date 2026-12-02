from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from baseline_fair.settings import METHODS


CONDITIONS = [
    "noniid_targeted",
    "iid_targeted",
    "noniid_untargeted",
    "iid_untargeted",
]

ALLOWED_DIFF_KEYS = {
    "method",
    "run_name",
    "output_dir",
    "reference_estimator",
    "reference_class_balanced",
    "reference_minibatches",
    "reference_batch_size",
    "reference_clip_norm",
    "reference_batched_robust",
}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_hash(value) -> str:
    blob = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def validate_pair(root: Path, condition: str, seed: int) -> tuple[bool, list[str]]:
    errors = []
    configs = {}
    actual = {}

    pairing_path = root / "pairing" / f"{condition}_seed{seed}.json"
    design_path = root / "design" / f"{condition}_seed{seed}.json"
    if not pairing_path.exists():
        errors.append("missing pairing manifest")
    if not design_path.exists():
        errors.append("missing design manifest")

    for method in METHODS:
        run = root / "runs" / f"formal_{condition}_{method}_seed{seed}"
        required = [
            run / "summary.json",
            run / "config.json",
            run / "round_metrics.csv",
            run / "client_class_distribution.csv",
            run / "malicious_clients.json",
            run / "reference_info.json",
            run / "baseline_method_provenance.json",
        ]
        if not all(p.exists() for p in required):
            errors.append(f"{method}: incomplete run")
            continue

        cfg = _read_json(run / "config.json")
        configs[method] = cfg
        mal = _read_json(run / "malicious_clients.json")
        ref = _read_json(run / "reference_info.json")
        rounds = pd.read_csv(run / "round_metrics.csv")
        if len(rounds) != 30:
            errors.append(f"{method}: expected 30 rounds, found {len(rounds)}")

        actual[method] = {
            "client_distribution": _sha256_file(run / "client_class_distribution.csv"),
            "malicious": _canonical_hash(sorted(int(x) for x in mal.get("clients", []))),
            "reference_indices": _canonical_hash(ref.get("selected_base_indices", [])),
            "reference_counts": _canonical_hash(ref.get("effective_class_counts", [])),
            "reference_size": int(ref.get("size", -1)),
        }

    if len(configs) == len(METHODS):
        keys = sorted(set().union(*(cfg.keys() for cfg in configs.values())))
        for key in keys:
            if key in ALLOWED_DIFF_KEYS:
                continue
            vals = [
                json.dumps(configs[m].get(key, "<MISSING>"), sort_keys=True, default=str)
                for m in METHODS
            ]
            if len(set(vals)) != 1:
                errors.append(f"unexpected shared-config mismatch: {key}")

    if len(actual) == len(METHODS):
        for field in [
            "client_distribution",
            "malicious",
            "reference_indices",
            "reference_counts",
            "reference_size",
        ]:
            if len({actual[m][field] for m in METHODS}) != 1:
                errors.append(f"actual paired input mismatch: {field}")

    return (len(errors) == 0), errors


def summarize(root: Path, expected_seeds: list[int]) -> None:
    rows = []
    validation_rows = []

    for condition in CONDITIONS:
        for seed in expected_seeds:
            ok, errors = validate_pair(root, condition, seed)
            validation_rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "status": "PASS" if ok else "FAIL",
                    "errors": " | ".join(errors),
                }
            )

            for method in METHODS:
                run = root / "runs" / f"formal_{condition}_{method}_seed{seed}"
                summary_path = run / "summary.json"
                metrics_path = run / "round_metrics.csv"
                if not (summary_path.exists() and metrics_path.exists()):
                    continue
                summary = _read_json(summary_path)
                metrics = pd.read_csv(metrics_path)
                tail = metrics.tail(10)
                acc_col = "accuracy" if "accuracy" in tail.columns else "test_accuracy"
                asr_col = "asr" if "asr" in tail.columns else "attack_success_rate"
                tail_acc = float(tail[acc_col].mean())
                tail_asr = float(tail[asr_col].mean()) if asr_col in tail.columns else float("nan")
                rows.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "method": method,
                        "rounds": len(metrics),
                        "tail10_accuracy": tail_acc,
                        "tail10_asr": tail_asr,
                        "final_accuracy": summary.get("final_accuracy"),
                        "final_asr": summary.get("final_asr"),
                        "run_dir": str(run),
                    }
                )

    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(root / "formal_per_seed.csv", index=False)

    val = pd.DataFrame(validation_rows)
    val.to_csv(root / "formal_validation.csv", index=False)

    if not per_seed.empty:
        agg = (
            per_seed.groupby(["condition", "method"], as_index=False)
            .agg(
                seeds=("seed", "nunique"),
                acc_mean=("tail10_accuracy", "mean"),
                acc_std=("tail10_accuracy", "std"),
                asr_mean=("tail10_asr", "mean"),
                asr_std=("tail10_asr", "std"),
            )
        )
        agg.to_csv(root / "formal_summary.csv", index=False)

    all_pass = len(val) == len(CONDITIONS) * len(expected_seeds) and bool(
        (val["status"] == "PASS").all()
    )
    report = [
        f"Formal baseline validation: {'PASS' if all_pass else 'FAIL'}",
        f"Expected seeds: {','.join(map(str, expected_seeds))}",
        "Metric rule: each seed = mean of final 10 rounds.",
        "The published controlled panel uses seed 1. Additional seeds are reported separately.",
    ]
    for _, r in val.iterrows():
        report.append(
            f"{r['condition']} seed{r['seed']}: {r['status']}"
            + (f" -- {r['errors']}" if r["errors"] else "")
        )
    (root / "formal_validation.txt").write_text("\n".join(report) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="./results_baseline_formal")
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    args = p.parse_args()
    summarize(Path(args.input_dir), args.seeds)


if __name__ == "__main__":
    main()
