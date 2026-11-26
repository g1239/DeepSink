"""Reproduce Figure 2 from the released head statistics with NumPy and matplotlib."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
READS = range(2, 13)
SIDES = (1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64)
DATASETS = {"COCO-96": "coco-96.npz", "Parti-96": "parti-96.npz"}
GROUPS = ("1×1 (scale 0)", "2×2 (scale 1)", "Other cached scales (incl. previous)", "Current scale")
COLORS = ("#4976ad", "#cf6339", "#9c9ca7", "#4d9a8e")


def load_statistics(data_dir):
    results = {}
    for dataset, filename in DATASETS.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"{path.name} is missing. See data/README.md for the data download."
            )
        with np.load(path, allow_pickle=False) as archive:
            # Reduce branch 0 with equal input and head weights.
            count = archive["count"][:, :, 0].mean(axis=(0, 1), dtype=np.float64)
            mass = archive["sink_mass"][:, :, 0].mean(axis=(0, 1), dtype=np.float64)
        grouped = []
        for read in READS:
            start = read * (read + 1) // 2
            sources = np.stack(
                (mass[start : start + read + 1] * 100, count[start : start + read + 1]),
                axis=-1,
            )
            grouped.append(
                np.stack(
                    (sources[0], sources[1], sources[2:read].sum(0), sources[read])
                )
            )
        results[dataset] = np.stack(grouped)
    return results


def early_share(grouped):
    return 100 * grouped[:, :2].sum(axis=1) / grouped.sum(axis=1)


def print_shares(statistics):
    for dataset, grouped in statistics.items():
        mass, count = early_share(grouped)[-1]
        print(f"{dataset} step-12 early share | mass {mass:.2f}% | count {count:.2f}%")


def plot(statistics):
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.35), layout="constrained")
    x = np.arange(len(READS))
    coco = statistics["COCO-96"]
    for metric, title, label in (
        (0, "Sink attention mass", "Sink mass (%)"),
        (1, "Number of sink positions", "Sinks per attention map"),
    ):
        axis = axes[metric]
        bottom = np.zeros(len(READS))
        for group, (name, color) in enumerate(zip(GROUPS, COLORS)):
            values = coco[:, group, metric]
            axis.bar(
                x,
                values,
                bottom=bottom,
                color=color,
                label=name,
                width=0.76,
                edgecolor="white",
                linewidth=0.6,
            )
            bottom += values
        axis.set_title(f"({chr(97 + metric)}) {title}", loc="left", fontsize=11)
        axis.set_ylabel(label)
    axes[1].legend(loc="upper left", fontsize=7, frameon=False, handlelength=1)

    axis = axes[2]
    for (dataset, grouped), style, marker in zip(
        statistics.items(), ("-", "--"), ("o", "s")
    ):
        mass, count = early_share(grouped).T
        axis.plot(
            x,
            mass,
            style,
            marker=marker,
            ms=3,
            color=COLORS[1],
            label=f"Mass, {dataset}",
        )
        axis.plot(
            x,
            count,
            style,
            marker=marker,
            ms=3,
            color=COLORS[2],
            label=f"Count, {dataset}",
        )
    axis.set_ylim(0, 105)
    axis.set_ylabel("Share of 1×1 + 2×2 (%)")
    axis.set_title("(c) Early-source share", loc="left", fontsize=11)
    axis.legend(loc="lower left", fontsize=7, frameon=False)
    for axis in axes:
        axis.set_xticks(x, [f"{read}\n{SIDES[read]}²" for read in READS], fontsize=7)
        axis.set_xlabel("Step (query grid size)")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e7e7e7")
        axis.spines[["top", "right"]].set_visible(False)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "head_stats")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs" / "count_vs_mass.png"
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    statistics = load_statistics(args.data)
    print_shares(statistics)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(statistics).savefig(args.output, dpi=200)
    print(f"Figure saved as {args.output.name}")


if __name__ == "__main__":
    main()
