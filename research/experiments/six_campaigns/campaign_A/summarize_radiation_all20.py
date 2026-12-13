"""Summarize the 20 matched groups and plot radius-four static exposure."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = ["b1_spectral", "b1_mds", "b1_spring"]
METHOD_LABELS = ["Spectral", "MDS", "Spring"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--figure", type=Path, required=True)
    ap.add_argument("--radius", type=float, default=4.0)
    args = ap.parse_args()
    d = pd.read_csv(args.input)
    d = d.loc[np.isclose(d["radius_in_pitches"], args.radius)].copy()
    d["group"] = d["key"].astype(str) + ":" + d["seed"].astype(str)
    rows = []
    for group, frame in d.groupby("group", sort=False):
        frame = frame.set_index("method").reindex(METHODS)
        exposure = frame["uncorrectable_area_mm2"].astype(float)
        costs = frame["hardware_complexity"].astype(float)
        rows.append({
            "group": group,
            "key": str(frame.iloc[0]["key"]),
            "seed": int(frame.iloc[0]["seed"]),
            "hardware_cost_spread_percent": 100 * (costs.max() - costs.min()) / costs.min(),
            "spectral_uncorrectable_area_mm2": float(exposure.loc["b1_spectral"]),
            "mds_uncorrectable_area_mm2": float(exposure.loc["b1_mds"]),
            "spring_uncorrectable_area_mm2": float(exposure.loc["b1_spring"]),
            "radiation_spread_mm2": float(exposure.max() - exposure.min()),
            "lowest_exposure_method": str(exposure.idxmin()),
            "highest_exposure_method": str(exposure.idxmax()),
        })
    summary = pd.DataFrame(rows).sort_values("radiation_spread_mm2", ascending=False)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary, index=False)

    plotted = d.pivot(index="group", columns="method", values="uncorrectable_area_mm2")
    order = summary["group"].tolist()
    matrix = plotted.reindex(index=order, columns=METHODS).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.6, 8.0), layout="constrained")
    im = ax.imshow(matrix, aspect="auto", cmap="magma", vmin=0)
    ax.set_xticks(range(3), METHOD_LABELS)
    ax.set_yticks(range(len(order)), [x.replace(":", " / seed ") for x in order])
    ax.set_title(f"All 20 matched groups · static uncorrectable area at {args.radius:g} pitches\n"
                 "Pre-routing geometric screen; not a circuit-level logical error rate",
                 loc="left", fontsize=13)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
            ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center", fontsize=8, color=color)
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Uncorrectable area (mm²)")
    ax.set_xlabel("Embedding method")
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180)
    fig.savefig(args.figure.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
