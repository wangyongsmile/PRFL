"""Recompute the released learning tables using only Python's standard library."""

import csv
import math
import statistics
from collections import defaultdict
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parent
METRICS = {"Acc": "accuracy", "ASR": "asr", "BRR": "brr", "MAR": "mar"}
STUDIES = {"baselines": (24, {1}), "d0": (11, set(range(1, 6))),
           "ablation": (6, set(range(1, 6)))}


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10),
            f"{context}: measured {actual} vs. expected {expected}")


def check_learning():
    runs = defaultdict(dict)
    for row in rows("mnist_round_metrics.csv"):
        key = (row["study"], row["condition"], int(row["seed"]))
        index = int(row["round"])
        run = runs[key]
        require(index not in run, f"Duplicate round {index} in {key}")
        run[index] = row
        for field in METRICS.values():
            require(0 <= float(row[field]) <= 1, f"Invalid {field} at {key}, round {index}")
        malicious = int(row["malicious_participants"])
        benign = int(row["participants"]) - malicious
        close(float(row["brr"]), 1 - int(row["selected_benign"]) / benign, key)
        close(float(row["mar"]), int(row["selected_malicious"]) / malicious, key)

    consumed = set()
    for study, (size, expected_seeds) in STUDIES.items():
        summary = rows(f"{study}.csv")
        require(len({r["condition"] for r in summary}) == len(summary) == size,
                f"Unexpected condition count for {study}")
        for row in summary:
            seeds = [int(s) for s in row["seeds"].split(";")]
            require(set(seeds) == expected_seeds and len(seeds) == int(row["seed_count"]),
                    f'Unexpected seed set: {row["condition"]}')
            require(row["rounds"] == "21-30", "Unexpected reporting window")
            means = defaultdict(list)
            for seed in seeds:
                key = (study, row["condition"], seed)
                require(key in runs and runs[key].keys() == set(range(1, 31)),
                        f"Expected rounds 1 through 30 in {key}")
                consumed.add(key)
                for label, field in METRICS.items():
                    mean = statistics.fmean(float(runs[key][r][field]) for r in range(21, 31))
                    means[label].append(100 * mean)
            for label, values in means.items():
                close(statistics.fmean(values), float(row[label]), (study, row["condition"], label))
                sd = row[f"{label}_sd_across_seeds"]
                if len(seeds) > 1:
                    close(statistics.stdev(values), float(sd), (study, row["condition"], label, "SD"))
                else:
                    require(sd == "", "Single-seed SD must be empty")
    require(consumed == runs.keys(), "Round records and summary tables cover different runs")
    for seed in STUDIES["d0"][1]:
        control = runs["d0", "imb20", seed]
        reused = runs["ablation", "full_prfl_imbalance20", seed]
        for index in control:
            for field in METRICS.values():
                close(float(control[index][field]), float(reused[index][field]), ("shared control", seed, index, field))
    print(f"Verified {len(consumed)} MNIST study records and {sum(map(len, runs.values()))} round entries, including five reused controls.")


def check_historical_accuracy():
    historical = rows("historical_accuracy.csv")
    keys = {(r["partition"], r["dataset"], r["attack"]) for r in historical}
    require(len(keys) == len(historical) == 16, "Expected 16 historical comparisons")
    for row in historical:
        difference = Decimal(row["prfl_accuracy_pct"]) - Decimal(row["fedavg_accuracy_pct"])
        require(difference == Decimal(row["gain_percentage_points"]), f"Accuracy gain mismatch: {row}")
    print("Verified arithmetic in 16 manuscript-reported accuracy comparisons.")


if __name__ == "__main__":
    check_learning()
    check_historical_accuracy()
