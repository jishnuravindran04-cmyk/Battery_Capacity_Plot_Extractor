"""Compare the synthetic reference coordinates with the extractor's raw CSV."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import mean


GROUPS = {"Series A": "blue", "Series B": "red"}
X_TOLERANCE_CYCLES = 4.0
Y_TOLERANCE_AH = 0.01


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(reference_csv, extracted_csv):
    reference = read_csv(reference_csv)
    extracted = read_csv(extracted_csv)
    print(f"{len(extracted)} extracted rows; {len(reference)} reference coordinates.")
    print(f"Nearest x within {X_TOLERANCE_CYCLES:g} cycles; y agreement within {Y_TOLERANCE_AH:g} Ah.")
    passed = len(reference) == 10 * len(GROUPS)
    for series, group in GROUPS.items():
        targets = [row for row in reference if row["series"] == series]
        samples = [(float(row["x"]), float(row["capacity"]))
                   for row in extracted if row["curve_group"] == group]
        cycles = [float(row["cycle"]) for row in targets]
        passed &= len(cycles) == len(set(cycles)) == 10
        passed &= all(isfinite(x) and isfinite(y) for x, y in samples)
        # Reference cycles are 100 apart, so the ±4-cycle windows are disjoint.
        errors = []
        for row in targets:
            cycle, capacity = float(row["cycle"]), float(row["capacity_ah"])
            nearby = [(x, y) for x, y in samples if abs(x - cycle) <= X_TOLERANCE_CYCLES]
            if nearby:
                x, y = min(nearby, key=lambda sample: abs(sample[0] - cycle))
                errors.append((abs(x - cycle), abs(y - capacity)))
        agreed = sum(dy <= Y_TOLERANCE_AH for _, dy in errors)
        passed &= agreed == len(targets)
        print(f"{series} ({group}): {len(samples)} rows, {len(errors)}/{len(targets)} x-matched, "
              f"{agreed}/{len(targets)} within both tolerances.")
        if errors:
            x_errors, y_errors = zip(*errors)
            print(f"  Max |dx| {max(x_errors):.3f} cycles; capacity MAE {mean(y_errors):.6f} Ah; "
                  f"max |dy| {max(y_errors):.6f} Ah.")

    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_csv", type=Path)
    parser.add_argument("extracted_csv", type=Path)
    parser.add_argument("--strict", action="store_true",
                        help="Exit nonzero unless all 20 reference coordinates meet both tolerances")
    args = parser.parse_args()
    if not compare(args.reference_csv, args.extracted_csv) and args.strict:
        parser.exit(1, "Synthetic verification failed. Expected ten passing references per series.\n")
