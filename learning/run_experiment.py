from __future__ import annotations

import argparse

from prfl.experiment import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified PRFL experiment runner")
    parser.add_argument("--method", default="prfl", choices=["fedavg", "median", "trimmed_mean", "krum", "multi_krum", "bulyan", "fltrust", "prfl", "prfl_all", "prfl_plain_score", "prfl_nosa", "prfl_random_guide", "prfl_biased_guide"])
    parser.add_argument("--dataset", default="mnist", choices=["fake", "mnist", "fashionmnist", "cifar", "cifar10", "cifar100"])
    parser.add_argument("--model", default="cnn", choices=["cnn", "resnet18", "resnet50"])
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--download", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fake-train-size", type=int, default=256)
    parser.add_argument("--fake-test-size", type=int, default=128)

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--num-users", type=int, default=10)
    parser.add_argument("--frac", type=float, default=1.0)
    parser.add_argument("--local-ep", type=int, default=1)
    parser.add_argument("--local-steps", type=int, default=0, help="Optional fixed optimizer steps per client. 0 keeps epoch-based training.")
    parser.add_argument("--local-bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--partition", default="dirichlet", choices=["iid", "shard", "dirichlet", "dirichlet_equal", "one_class"])
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--shards-per-user", type=int, default=2)
    parser.add_argument("--client-holdout-ratio", type=float, default=0.1)
    parser.add_argument("--partition-seed", type=int, default=2026)

    parser.add_argument("--attack-type", default="targeted_label_flip", choices=["none", "targeted_label_flip", "random_label", "sign_flip", "gaussian"])
    parser.add_argument("--malicious-fraction", type=float, default=0.3)
    parser.add_argument("--attack-scale", type=float, default=5.0)
    parser.add_argument("--malicious-selection", default="random", choices=["random", "stratified_by_class"])

    parser.add_argument("--selected-count", type=int, default=0)
    parser.add_argument("--selected-ratio", type=float, default=0.6)
    parser.add_argument("--tau-c", type=int, default=2)
    parser.add_argument("--tau-k", type=int, default=2)
    parser.add_argument("--trim-ratio", type=float, default=0.2)

    parser.add_argument("--reference-ratio", type=float, default=0.01)
    parser.add_argument("--reference-size", type=int, default=0)
    parser.add_argument("--reference-pool-ratio", type=float, default=0.02)
    parser.add_argument("--reference-pool-size", type=int, default=0, help="Optional fixed balanced reference superpool size reserved before client partitioning. Use the same value across a D0-size sweep so client data stay identical.")
    parser.add_argument("--reference-nested-sampling", action=argparse.BooleanOptionalAction, default=False, help="When enabled, D0 samples are deterministic per-class prefixes of the fixed reference superpool, so smaller D0 sets are nested in larger ones for size sensitivity experiments.")
    parser.add_argument("--reference-label-noise", type=float, default=0.0)
    parser.add_argument("--reference-imbalance-ratio", type=float, default=1.0)
    parser.add_argument("--reference-mismatch-level", type=float, default=-1.0, help="Controlled D0 class-distribution mismatch xi in [0,1); -1 disables the controlled mismatch mode.")
    parser.add_argument("--reference-dominant-class", type=int, default=0)
    parser.add_argument("--reference-superpool-mismatch-max", type=float, default=-1.0, help="For a D0 xi sweep, reserve a balanced superpool large enough for this maximum xi. Set the same value for every run in the sweep.")
    parser.add_argument("--reference-missing-classes", type=int, default=0)
    parser.add_argument("--reference-domain-shift", default="none", choices=["none", "gaussian", "brightness", "contrast", "invert"])
    parser.add_argument("--reference-shift-level", type=float, default=0.0)
    parser.add_argument("--reference-estimator", default="geometric_median", choices=["mean", "clipped_mean", "coordinate_median", "geometric_median"])
    parser.add_argument("--reference-class-balanced", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reference-batching", default="stratified", choices=["stratified", "random"])
    parser.add_argument("--reference-minibatches", type=int, default=5)
    parser.add_argument("--reference-batch-size", type=int, default=32)
    parser.add_argument("--reference-local-ep", type=int, default=0, help="Reference local epochs. <=0 means inherit --local-ep, matching Algorithm 1's common R_l.")
    parser.add_argument("--reference-steps", type=int, default=0, help="Optional fixed optimizer steps per reference mini-batch. <=0 inherits --local-steps when that is positive.")
    parser.add_argument("--reference-clip-norm", type=float, default=10.0)
    parser.add_argument("--geometric-median-iterations", type=int, default=20)
    parser.add_argument("--reference-seed", type=int, default=3001)

    parser.add_argument("--oracle-clean-metrics", action=argparse.BooleanOptionalAction, default=False, help="Evaluation only: compute counterfactual clean client updates to estimate g*_r, Delta, rho and tau. Never used for PRFL selection.")
    parser.add_argument("--summary-tail-rounds", type=int, default=10)

    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--fairness-eval-clients", type=int, default=100, help="<0 disables final client-holdout evaluation; 0 means all clients.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--num-workers", type=int, default=0, help="For Windows reproducibility use 0 in the D0 study")
    parser.add_argument("--pin-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--matmul-precision", default="high", choices=["highest", "high", "medium"])
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--run-name", default="")
    return parser


if __name__ == "__main__":
    run_experiment(build_parser().parse_args())
