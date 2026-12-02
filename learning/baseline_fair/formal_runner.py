from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import prfl.experiment as core_experiment

from .aggregation import baseline_aggregate_updates
from .pairing import create_pairing_snapshot
from .settings import METHODS, METHOD_METADATA, _common_argv, _condition_settings


def _write_method_metadata(run_dir: Path, method: str) -> None:
    meta = dict(METHOD_METADATA[method])
    meta["preflight_only"] = False
    meta["formal_baseline_run"] = True
    (run_dir / "baseline_method_provenance.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def run_formal(cli, methods: Iterable[str] = METHODS) -> None:
    out = Path(cli.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs_root = out / "runs"
    pairing_root = out / "pairing"
    design_root = out / "design"
    runs_root.mkdir(parents=True, exist_ok=True)
    pairing_root.mkdir(parents=True, exist_ok=True)
    design_root.mkdir(parents=True, exist_ok=True)

    pairing_args = _common_argv(cli, "prfl")
    pairing_path = pairing_root / f"{cli.condition}_seed{cli.seed}.json"
    create_pairing_snapshot(pairing_args, pairing_path)

    design = {
        "purpose": "Paired MNIST baseline comparison",
        "status": "FORMAL BASELINE EXPERIMENT",
        "condition": cli.condition,
        "epochs": int(cli.epochs),
        "seed": int(cli.seed),
        "methods": list(methods),
        "metric_rule": {
            "per_seed": "mean over the final 10 global rounds",
            "table": "published controlled panel: seed 1; additional seeds are independent replications",
        },
        "shared": {
            "dataset": "MNIST",
            "n": 10,
            "partition": _condition_settings(cli.condition)["partition_label"],
            "dirichlet_alpha": (
                1.0 if _condition_settings(cli.condition)["partition"] == "dirichlet_equal" else None
            ),
            "malicious_fraction": 0.5,
            "attack": _condition_settings(cli.condition)["attack_label"],
            "batch_size": 32,
            "local_epochs": 5,
            "learning_rate": 0.01,
            "momentum": 0.9,
            "D0_size": 600,
            "reference_pool_size": 3000,
            "k": 5,
        },
        "allowed_method_specific_differences": METHOD_METADATA,
    }
    (design_root / f"{cli.condition}_seed{cli.seed}.json").write_text(
        json.dumps(design, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    original = core_experiment.aggregate_updates
    core_experiment.aggregate_updates = baseline_aggregate_updates
    try:
        for method in methods:
            args = _common_argv(cli, method)
            args.run_name = f"formal_{cli.condition}_{method}_seed{cli.seed}"
            args.output_dir = str(runs_root)
            run_dir = runs_root / args.run_name

            if (run_dir / "summary.json").exists() and not cli.force:
                print(f"[skip] {args.run_name}: summary.json exists")
                continue

            print(
                f"\n[baseline-formal] method={method} "
                f"condition={cli.condition} seed={cli.seed} rounds={cli.epochs}"
            )
            core_experiment.run_experiment(args)
            _write_method_metadata(run_dir, method)
    finally:
        core_experiment.aggregate_updates = original
