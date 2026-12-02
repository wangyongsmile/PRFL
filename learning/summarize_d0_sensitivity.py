"""Reconstruct the sensitivity table from the final ten rounds of each seed."""

import argparse
import csv
import re
from pathlib import Path
from statistics import mean

FACTORS = {"size": "reference size", "noise": "label noise (%)",
           "imb": "class imbalance", "missing": "missing classes", "shift": "Gaussian shift"}
METRICS = {"Acc": "accuracy", "ASR": "asr", "BRR": "brr", "MAR": "mar"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results_d0_main"))
    options = parser.parse_args()
    groups = {}
    for path in sorted((options.input_dir / "runs").glob("d0main_*/round_metrics.csv")):
        match = re.fullmatch(r"d0main_(size|noise|imb|missing|shift)(\d+)_seed(\d+)", path.parent.name)
        if not match:
            continue
        tag, value, seed = match.groups()
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if [int(r["round"]) for r in rows] != list(range(1, 31)):
            raise ValueError(f"{path}: expected complete rounds 1 through 30")
        level = int(value) / 100 if tag == "shift" else int(value)
        groups.setdefault((tag, level), {})[int(seed)] = {
            key: 100 * mean(float(row[source]) for row in rows[-10:])
            for key, source in METRICS.items()
        }
    expected = {"size": [100, 600, 3000], "noise": [20, 40], "imb": [10, 20],
                "missing": [2, 4], "shift": [0.2, 0.4]}
    output = []
    for tag, levels in expected.items():
        for level in levels:
            seeds = groups.get((tag, level), {})
            if set(seeds) != set(range(1, 6)):
                raise ValueError(f"{tag} {level}: expected seeds 1-5, got {sorted(seeds)}")
            row = {"factor": FACTORS[tag], "level": level, "seeds": 5}
            row.update({key: mean(item[key] for item in seeds.values()) for key in METRICS})
            output.append(row)
    destination = options.input_dir / "d0_table.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print(destination)


if __name__ == "__main__":
    main()
