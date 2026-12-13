"""Plot the four prespecified matched layout groups at the four-pitch burst radius."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True, help="static_exposure.csv")
    ap.add_argument("--output", type=Path, required=True, help="PNG path")
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    d = df.loc[df["radius_in_pitches"] == 4].copy()
    d["group"] = d["key"].astype(str) + " / seed " + d["seed"].astype(str)
    groups = list(dict.fromkeys(d["group"]))
    methods = ["b1_spectral", "b1_mds", "b1_spring"]
    labels = {"b1_spectral": "Spectral", "b1_mds": "MDS", "b1_spring": "Spring"}
    colors = {"b1_spectral": "#3478a8", "b1_mds": "#e58b32", "b1_spring": "#3b936d"}

    fig, ax = plt.subplots(figsize=(10.4, 5.6), layout="constrained")
    width = 0.22
    xs = range(len(groups))
    for index, method in enumerate(methods):
        vals = []
        for group in groups:
            row = d.loc[(d["group"] == group) & (d["method"] == method)]
            vals.append(float(row.iloc[0]["uncorrectable_area_mm2"]) if len(row) else 0.0)
        positions = [x + (index - 1) * width for x in xs]
        bars = ax.bar(positions, vals, width=width, color=colors[method], label=labels[method])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax.set_xticks(list(xs), groups)
    ax.set_ylabel("Static uncorrectable area (mm²)")
    ax.set_title("Nearly cost-matched embeddings can have different burst exposure\n"
                 "Pre-routing geometry · circular burst radius = 4 hardware pitches",
                 fontsize=14, loc="left", color="#222222")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper right")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    fig.savefig(args.output.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
