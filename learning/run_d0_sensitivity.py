from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


# Compact, one-factor-at-a-time D0 sensitivity grid.
# The nominal setting is D0=600, clean/balanced/full-class/no-shift.
# Each factor changes ONE property of D0 while all FL/attack/PRFL settings stay fixed.
FACTOR_LEVELS = {
    "size": [100, 600, 3000],            # ~0.17%, 1%, 5% of MNIST training set
    "noise": [0.0, 0.2, 0.4],           # label-noise ratio
    "imbalance": [1.0, 10.0, 20.0],     # max/min class-count ratio
    "missing": [0, 2, 4],               # number of missing reference classes
    "shift": [0.0, 0.2, 0.4],           # Gaussian input shift strength
}

NOMINAL = {
    "size": 600,
    "noise": 0.0,
    "imbalance": 1.0,
    "missing": 0,
    "shift": 0.0,
}


def run(cmd: list[str], dry_run: bool = False) -> None:
    print("\n" + "=" * 110, flush=True)
    print(" ".join(cmd), flush=True)
    print("=" * 110, flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def build_common(args, seed: int) -> list[str]:
    """Build the fixed MNIST training configuration shared by the D0 conditions."""
    cmd = [
        sys.executable, str(Path(__file__).with_name("run_experiment.py")),
        "--method", "prfl",
        "--dataset", "mnist",
        "--model", "cnn",
        "--data-dir", args.data_dir,
        "--download",
        "--epochs", str(args.epochs),
        "--num-users", "10",
        "--frac", "1.0",
        "--partition", "dirichlet_equal",
        "--dirichlet-alpha", str(args.dirichlet_alpha),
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
        # Fixed balanced superpool.  D0 size changes do not change client data.
        "--reference-size", "600",
        "--reference-pool-size", "3000",
        "--reference-nested-sampling",
        "--reference-mismatch-level", "-1",
        "--reference-superpool-mismatch-max", "-1",
        "--reference-missing-classes", "0",
        "--reference-imbalance-ratio", "1.0",
        "--reference-label-noise", "0.0",
        "--reference-domain-shift", "none",
        "--reference-shift-level", "0.0",
        # Keep the robust guiding-gradient construction frozen.
        "--reference-estimator", "geometric_median",
        "--reference-class-balanced",
        "--reference-batching", "stratified",
        "--reference-minibatches", "5",
        "--reference-batch-size", "32",
        "--reference-local-ep", "0",  # inherit local-ep=5
        "--reference-clip-norm", "10.0",
        "--geometric-median-iterations", "20",
        "--reference-seed", str(3000 + seed),
        # Do not enable oracle-clean metrics in formal runs: they are evaluation-only
        # and materially increase runtime.  The paper ablation needs Acc/ASR/BRR/MAR/F1.
        "--fairness-eval-clients", "-1",
        "--summary-tail-rounds", str(args.tail_rounds),
        "--seed", str(seed),
        "--device", args.device,
        "--num-workers", "0",
        "--output-dir", str(Path(args.output_dir) / "runs"),
    ]

    # Optional diagnostic speed cap.  NEVER use it for final paper results.
    if args.local_steps > 0:
        cmd += ["--local-steps", str(args.local_steps), "--reference-steps", str(args.local_steps)]
    if args.oracle_clean_metrics:
        cmd += ["--oracle-clean-metrics"]
    return cmd


def add_factor(cmd: list[str], factor: str, level) -> tuple[list[str], str]:
    cmd = list(cmd)
    if factor == "size":
        cmd += ["--reference-size", str(int(level))]
        tag = f"size{int(level)}"
    elif factor == "noise":
        cmd += ["--reference-label-noise", str(float(level))]
        tag = f"noise{int(round(float(level) * 100)):02d}"
    elif factor == "imbalance":
        cmd += ["--reference-imbalance-ratio", str(float(level))]
        tag = f"imb{int(level)}"
    elif factor == "missing":
        cmd += ["--reference-missing-classes", str(int(level))]
        tag = f"missing{int(level)}"
    elif factor == "shift":
        if float(level) == 0.0:
            cmd += ["--reference-domain-shift", "none", "--reference-shift-level", "0.0"]
        else:
            cmd += ["--reference-domain-shift", "gaussian", "--reference-shift-level", str(float(level))]
        tag = f"shift{int(round(float(level) * 100)):02d}"
    else:
        raise ValueError(f"Unknown factor: {factor}")
    return cmd, tag


def run_condition(args, factor: str, level, seed: int) -> None:
    common = build_common(args, seed)
    cmd, tag = add_factor(common, factor, level)
    name = f"d0main_{tag}_seed{seed}"
    summary = Path(args.output_dir) / "runs" / name / "summary.json"
    if summary.exists() and not args.force:
        print(f"[skip] {name}: summary.json already exists", flush=True)
        return
    cmd += ["--run-name", name]
    run(cmd, args.dry_run)


def write_design(args) -> None:
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    design = {
        "purpose": "supplementary D0 sensitivity only; does not replace prior main-paper results",
        "dataset": "MNIST",
        "method": "PRFL",
        "non_iid": {
            "partition": "dirichlet_equal",
            "dirichlet_alpha": args.dirichlet_alpha,
            "reason": "label-skew Non-IID with equal client sizes to isolate D0 effects",
        },
        "fixed_settings": {
            "num_users": 10,
            "malicious_fraction": 0.5,
            "attack": "targeted_label_flip",
            "selected_count_k": 5,
            "local_epochs": 5,
            "batch_size": 32,
            "learning_rate": 0.01,
            "nominal_D0_size": 600,
            "reference_pool_size": 3000,
            "reference_estimator": "class-balanced clipped mini-batch geometric median",
        },
        "factor_levels": FACTOR_LEVELS,
        "nominal": NOMINAL,
        "stage": args.stage,
        "seeds": args.seeds,
        "global_rounds": args.epochs,
        "diagnostic_local_steps": args.local_steps,
        "warning": "If diagnostic_local_steps > 0, results are preflight only and must not be reported as final paper results.",
    }
    with open(Path(args.output_dir) / "study_design.json", "w", encoding="utf-8") as f:
        json.dump(design, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled supplementary D0 sensitivity study for PRFL")
    parser.add_argument("--stage", choices=["preflight", "formal"], required=True)
    parser.add_argument("--factor", choices=["all", *FACTOR_LEVELS.keys()], default="all")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--output-dir", default="./results_d0_main")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Global rounds for the dedicated D0 ablation. The paper uses 30 rounds.")
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    parser.add_argument("--dirichlet-alpha", type=float, default=1.0)
    parser.add_argument("--tail-rounds", type=int, default=10)
    parser.add_argument("--local-steps", type=int, default=0,
                        help="Diagnostic ONLY. >0 truncates local training and must not be used for final paper results.")
    parser.add_argument("--oracle-clean-metrics", action="store_true",
                        help="Diagnostic only; adds expensive counterfactual clean-update metrics.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage == "formal" and args.local_steps > 0:
        raise SystemExit("ERROR: --local-steps is diagnostic only. Do not use it with --stage formal.")

    write_design(args)

    if args.stage == "preflight":
        # Nominal D0 only.  Use one seed; the caller controls --epochs.
        seed = args.seeds[0] if args.seeds else 1
        run_condition(args, "size", 600, seed)
        return

    factors = list(FACTOR_LEVELS) if args.factor == "all" else [args.factor]
    for seed in args.seeds:
        # Run the shared nominal condition exactly once per seed.
        run_condition(args, "size", 600, seed)
        for factor in factors:
            for level in FACTOR_LEVELS[factor]:
                if level == NOMINAL[factor]:
                    continue
                run_condition(args, factor, level, seed)


if __name__ == "__main__":
    main()
