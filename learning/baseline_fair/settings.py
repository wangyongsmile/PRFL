from argparse import Namespace
from pathlib import Path
from run_experiment import build_parser as build_core_parser


METHODS = ["fedavg", "median", "trimmed_mean", "fltrust", "foundationfl", "prfl"]

METHOD_METADATA = {
    "fedavg": {
        "display_name": "FedAVG",
        "code_source": "current PRFL project core: prfl/aggregators.py",
        "method_specific": "arithmetic mean over all participating updates",
        "reference_requirement": "none (shared D0 is constructed for pairing audit but unused)",
    },
    "median": {
        "display_name": "Median",
        "code_source": "current PRFL project core: prfl/aggregators.py",
        "method_specific": "coordinate-wise median",
        "reference_requirement": "none",
    },
    "trimmed_mean": {
        "display_name": "Trimmed Mean",
        "code_source": "current PRFL project core: prfl/aggregators.py",
        "method_specific": "coordinate-wise trim_ratio=0.2; with n=10 trims 2 largest and 2 smallest values per coordinate",
        "reference_requirement": "none",
    },
    "fltrust": {
        "display_name": "FLTrust",
        "code_source": "current PRFL project FLTrust-style implementation: prfl/aggregators.py",
        "method_specific": "ReLU cosine trust + guide-norm scaling; no PRFL top-k",
        "reference_requirement": "same 600-sample D0 indices as PRFL; ordinary whole-reference mean guide (see runner override)",
    },
    "foundationfl": {
        "display_name": "FoundationFL",
        "code_source": "External FoundationFL synthetic-update implementation with the study trimmed mean",
        "method_specific": "FoundationFL + Trimmed Mean; b=5; num_synthetic=n/2=5",
        "reference_requirement": "none",
    },
    "prfl": {
        "display_name": "PRFL",
        "code_source": "current PRFL project core",
        "method_specific": "robust guide + k-SGQ top-k with k=5; selected mean abstraction",
        "reference_requirement": "600-sample D0; class-balanced/clip/geometric-median robust guide",
    },
}


def _condition_settings(condition: str) -> dict:
    settings = {
        "noniid_targeted": {
            "partition": "dirichlet_equal",
            "dirichlet_alpha": 1.0,
            "attack_type": "targeted_label_flip",
            "partition_label": "equal-size Dirichlet label skew",
            "attack_label": "targeted_label_flip (i -> 9-i)",
        },
        "iid_targeted": {
            "partition": "iid",
            "dirichlet_alpha": 1.0,
            "attack_type": "targeted_label_flip",
            "partition_label": "IID",
            "attack_label": "targeted_label_flip (i -> 9-i)",
        },
        "noniid_untargeted": {
            "partition": "dirichlet_equal",
            "dirichlet_alpha": 1.0,
            "attack_type": "sign_flip",
            "partition_label": "equal-size Dirichlet label skew",
            "attack_label": "untargeted sign-flipping update (scale=5.0)",
        },
        "iid_untargeted": {
            "partition": "iid",
            "dirichlet_alpha": 1.0,
            "attack_type": "sign_flip",
            "partition_label": "IID",
            "attack_label": "untargeted sign-flipping update (scale=5.0)",
        },
    }
    if condition not in settings:
        raise ValueError(f"Unsupported condition: {condition}")
    return settings[condition]


def _common_argv(cli, method: str) -> Namespace:
    condition = cli.condition
    cond = _condition_settings(condition)

    argv = [
        "--method", "fedavg",  # parser placeholder; method is set after parsing
        "--dataset", "mnist",
        "--model", "cnn",
        "--data-dir", cli.data_dir,
        "--download",
        "--epochs", str(cli.epochs),
        "--num-users", "10",
        "--frac", "1.0",
        "--local-ep", "5",
        "--local-bs", "32",
        "--lr", "0.01",
        "--momentum", "0.9",
        "--partition", cond["partition"],
        "--dirichlet-alpha", str(cond["dirichlet_alpha"]),
        "--client-holdout-ratio", "0.0",
        "--partition-seed", str(2025 + cli.seed),
        "--attack-type", cond["attack_type"],
        "--attack-scale", "5.0",
        "--malicious-fraction", "0.5",
        "--malicious-selection", "random",
        "--selected-count", "5",
        "--tau-c", "3",
        "--tau-k", "3",
        "--trim-ratio", "0.2",
        "--reference-size", "600",
        "--reference-pool-size", "3000",
        "--reference-nested-sampling",
        "--reference-label-noise", "0.0",
        "--reference-imbalance-ratio", "1.0",
        "--reference-mismatch-level", "-1",
        "--reference-superpool-mismatch-max", "-1",
        "--reference-missing-classes", "0",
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
        "--reference-seed", str(3000 + cli.seed),
        "--summary-tail-rounds", str(min(10, cli.epochs)),
        "--fairness-eval-clients", "-1",
        "--seed", str(cli.seed),
        "--device", cli.device,
        "--num-workers", "0",
        "--output-dir", str(Path(cli.output_dir) / "runs"),
        "--run-name", f"formal_{condition}_{method}_seed{cli.seed}",
    ]
    args = build_core_parser().parse_args(argv)
    args.method = method

    # Fair-reference rule:
    # - PRFL uses its current robust guiding estimator unchanged.
    # - FLTrust uses the same D0 sample indices/size, but an ordinary whole-D0
    #   reference update rather than PRFL's robust mini-batch estimator.
    #   The current core compute_reference_update can express this using one
    #   full-reference batch and mean estimator without clipping/class weights.
    if method == "fltrust":
        args.reference_estimator = "mean"
        args.reference_class_balanced = False
        args.reference_batched_robust = False
        args.reference_minibatches = 1
        args.reference_batch_size = 600
        args.reference_clip_norm = 0.0
    return args
