"""Generate the original synthetic capacity plot and its reference coordinates."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import pymupdf


SERIES = (
    ("Series A", "#1762a5", 3.04, 0.25, 0.13),
    ("Series B", "#b45022", 2.87, 0.42, 0.20),
)
CYCLES = range(50, 951, 100)


def generate(output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    figure.subplots_adjust(left=0.17, bottom=0.24, right=0.95, top=0.77)
    colors = "#243247"
    figure.text(0.17, 0.91, "Capacity fade over cycling", size=19, weight="bold", color=colors)
    figure.text(0.17, 0.84, "Synthetic lithium-ion example · illustrative data", size=11, color="#44546a")

    with (output / "ground_truth.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["series", "cycle", "capacity_ah"])
        for name, color, initial, linear, quadratic in SERIES:
            capacity = [
                round(initial - linear * (cycle / 1000) - quadratic * (cycle / 1000) ** 2, 6)
                for cycle in CYCLES
            ]
            writer.writerows((name, cycle, value) for cycle, value in zip(CYCLES, capacity))
            axis.plot(CYCLES, capacity, linestyle="-", color=color,
                      linewidth=1.7, label=name)

    axis.set(
        xlim=(0, 1000), ylim=(2.0, 3.2),
        xticks=range(0, 1001, 200), yticks=[2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2],
        xlabel="Cycles", ylabel="Capacity (Ah)",
    )
    axis.xaxis.label.set_size(12)
    axis.xaxis.labelpad = 0
    axis.yaxis.label.set_size(12)
    axis.tick_params(labelsize=10)
    axis.tick_params(axis="x", labelsize=9, pad=2)
    for spine in axis.spines.values():
        spine.set_linewidth(1.3)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False, fontsize=10)
    pdf = output / "capacity_cycles.pdf"
    timestamp = datetime(2000, 1, 1, tzinfo=timezone.utc)
    figure.savefig(pdf, metadata={"Title": "Synthetic lithium-ion capacity fade",
                                   "CreationDate": timestamp, "ModDate": timestamp})
    plt.close(figure)

    with pymupdf.open(pdf) as document:
        document[0].get_pixmap(dpi=160, alpha=False).save(output / "preview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the generated inputs")
    generate(parser.parse_args().output)
