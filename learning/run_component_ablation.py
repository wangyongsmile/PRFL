from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_experiment import build_parser as build_core_parser
from prfl_ablation.experiment import VARIANT_SPECS, run_variant
from prfl_ablation.summarize import summarize


FORMAL_SEEDS = [1, 2, 3, 4, 5]
NEW_VARIANTS = ["A0", "A1", "A2", "A3", "B1"]


def _core_args(cli, seed: int, variant_code: str):
    spec = VARIANT_SPECS[variant_code]
    core_argv = [
        "--method", "prfl",
        "--dataset", "mnist",
        "--model", "cnn",
        "--data-dir", cli.data_dir,
        "--download",
        "--epochs", str(cli.epochs),
        "--num-users", "10",
        "--frac", "1.0",
        "--partition", "dirichlet_equal",
        "--dirichlet-alpha", "1.0",
        "--client-holdout-ratio", "0.0",
        "--partition-seed", str(2025 + seed),
        "--local-ep", "5",
        "--local-bs", "32",
        "--lr", "0.01",
        "--momentum", "0.9",
        "--attack-type", "targeted_label_flip",
        "--malicious-fraction", "0.5",
        "--malicious-selection", "random",
        "--selected-count", "5",
        "--tau-c", "3",
        "--tau-k", "3",
        "--reference-size", "600",
        "--reference-pool-size", "3000",
        "--reference-nested-sampling",
        "--reference-mismatch-level", "-1",
        "--reference-superpool-mismatch-max", "-1",
        "--reference-missing-classes", "0",
        "--reference-imbalance-ratio", str(spec["reference_imbalance_ratio"]),
        "--reference-label-noise", "0.0",
        "--reference-domain-shift", "none",
        "--reference-shift-level", "0.0",
        "--reference-estimator", "geometric_median",
        "--reference-class-balanced",
        "--reference-batching", "stratified",
        "--reference-minibatches", "5",
        "--reference-batch-size", "32",
        "--reference-local-ep", "0",
        "--reference-clip-norm", "10.0",
        "--geometric-median-iterations", "20",
        "--reference-seed", str(3000 + seed),
        "--fairness-eval-clients", "-1",
        "--summary-tail-rounds", "10",
        "--seed", str(seed),
        "--device", cli.device,
        "--num-workers", "0",
        "--output-dir", str(Path(cli.output_dir) / "runs"),
        "--run-name", f"{variant_code}_{spec['variant']}_{spec['reference_condition']}_seed{seed}",
    ]
    if cli.local_steps > 0:
        core_argv += ["--local-steps", str(cli.local_steps), "--reference-steps", str(cli.local_steps)]
    args = build_core_parser().parse_args(core_argv)
    return args


def _write_design(cli):
    out = Path(cli.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    design = {
        "study": "Paired component ablation",
        "principle": "variant switches only; current prfl core files and prior results are not modified",
        "paired_settings": {
            "dataset": "MNIST",
            "num_clients": 10,
            "partition": "equal-size Dirichlet label skew",
            "dirichlet_alpha": 1.0,
            "malicious_fraction": 0.5,
            "attack": "targeted_label_flip",
            "selected_count_k": 5,
            "D0_size": 600,
            "batch_size": 32,
            "local_epochs": 5,
            "learning_rate": 0.01,
            "global_rounds": cli.epochs,
            "seeds": cli.seeds,
            "partition_seed_per_seed": "2025 + seed",
            "reference_seed_per_seed": "3000 + seed",
        },
        "variants": {
            "A0": "full_prfl: robust reference + k-SGQ top-k + selective secure aggregation abstraction",
            "A1": "no_ksgq: no filtering; all participating clients enter aggregation",
            "A2": "naive_reference: same D0 whole-dataset ordinary reference update; no class balancing/clipping/geometric median",
            "A3": "plaintext_aggregation: Full reference + k-SGQ; same selected updates averaged in plaintext; secure/plain arithmetic difference logged",
            "B0": "full_prfl_imbalance20: reused from existing D0 sensitivity raw logs",
            "B1": "naive_reference_imbalance20: same 20:1 D0 but naive reference estimator",
        },
        "reporting": "For each seed, average rounds 21-30; then average the five seed-level values, matching the reference sensitivity study.",
        "secure_aggregation_scope_note": "The current D0 utility runner represents the decoded secure aggregate as the mean of selected updates. A3 is therefore an arithmetic/utility equivalence check, not a cryptographic runtime benchmark.",
    }
    (out / "study_design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Paired component ablation for PRFL")
    p.add_argument("--stage", choices=["preflight", "formal", "summarize"], required=True)
    p.add_argument("--variants", nargs="*", choices=NEW_VARIANTS, default=NEW_VARIANTS)
    p.add_argument("--d0-results", default="./results_d0_main", help="Existing D0 sensitivity results directory; used to reuse B0 imbalance20")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--output-dir", default="./results_component_ablation")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seeds", type=int, nargs="*", default=FORMAL_SEEDS)
    p.add_argument("--local-steps", type=int, default=0, help="PREFLIGHT ONLY. Formal paper runs must use 0.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    if args.stage == "formal":
        if args.epochs != 30:
            raise SystemExit("Formal ablation is locked to 30 global rounds to match the reference sensitivity study.")
        if sorted(args.seeds) != FORMAL_SEEDS:
            raise SystemExit("Formal ablation is locked to seeds 1 2 3 4 5 to match the reference sensitivity study.")
        if args.local_steps != 0:
            raise SystemExit("Formal ablation must use full epoch-based local training; --local-steps must be 0.")
    elif args.stage == "preflight":
        if args.seeds == FORMAL_SEEDS:
            args.seeds = [1]
        if args.epochs == 30:
            args.epochs = 2

    if args.stage == "summarize":
        all_runs, table, report = summarize(args.output_dir, args.d0_results, tail_rounds=10)
        print(f"Collected {len(all_runs)} per-seed records; validation={report.get('status')}")
        if not table.empty:
            print(table.to_string(index=False))
        return

    _write_design(args)

    # A0 first so A3 can later be audited against the full-PRFL selected sets.
    ordered = [v for v in ["A0", "A1", "A2", "A3", "B1"] if v in args.variants]
    for seed in args.seeds:
        for variant_code in ordered:
            spec = VARIANT_SPECS[variant_code]
            run_name = f"{variant_code}_{spec['variant']}_{spec['reference_condition']}_seed{seed}"
            run_dir = Path(args.output_dir) / "runs" / run_name
            if (run_dir / "per_run_summary.csv").exists() and not args.force:
                print(f"[skip] {run_name}: per_run_summary.csv exists")
                continue
            core_args = _core_args(args, seed, variant_code)
            run_variant(core_args, variant_code)

    # Reuse B0 and build study-level CSVs after every execution.  In preflight,
    # validation will naturally remain incomplete for missing seeds/variants.
    d0_path = Path(args.d0_results)
    if d0_path.exists():
        all_runs, table, report = summarize(args.output_dir, d0_path, tail_rounds=10)
    else:
        all_runs, table, report = summarize(args.output_dir, None, tail_rounds=10)
        print(f"WARNING: {d0_path} not found; B0 reuse/paired B checks were skipped.")
    print(f"\nStudy summary: {len(all_runs)} per-seed records; validation={report.get('status')}")
    if not table.empty:
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
