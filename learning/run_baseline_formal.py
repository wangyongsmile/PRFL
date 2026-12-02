from __future__ import annotations

import argparse

from baseline_fair.settings import METHODS
from baseline_fair.formal_runner import run_formal


CONDITIONS = [
    "noniid_targeted",
    "iid_targeted",
    "noniid_untargeted",
    "iid_untargeted",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PRFL controlled formal baseline experiment")
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--seed", type=int, choices=[1, 2, 3, 4, 5], required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default="./results_baseline_formal")
    p.add_argument("--force", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.epochs != 30:
        raise SystemExit("Formal baseline protocol is locked to 30 global rounds.")
    if "foundationfl" in args.methods:
        from baseline_fair.aggregation import foundation_class
        foundation_class()
    run_formal(args, args.methods)


if __name__ == "__main__":
    main()
