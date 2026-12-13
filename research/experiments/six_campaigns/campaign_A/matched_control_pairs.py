"""Screen matched embedding runs for near-equal HAL hardware cost.

This is the reproducible candidate-selection step for campaign A. It reads the
published HAL benchmark CSV from Yucheng-He/qec-embedding and identifies code / seed
groups with all three continuous embedding methods (spectral, MDS, spring).
The output is not a radiation result; it identifies controlled comparisons for the
subsequent exposure and circuit-level analyses.

Usage:
    python matched_control_pairs.py INPUT.csv OUTPUT_DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

METHODS = ("b1_spectral", "b1_mds", "b1_spring")
LABELS = {"b1_spectral": "Spectral", "b1_mds": "MDS", "b1_spring": "Spring"}


def matched_groups(source: Path) -> pd.DataFrame:
    df = pd.read_csv(source)
    required = {"ok", "key", "seed", "method", "hardware_complexity"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    ok = df["ok"].astype(str).str.strip().str.lower().isin({"true", "1"})
    candidates = df[ok & df["method"].isin(METHODS)].copy()
    candidates["hardware_complexity"] = pd.to_numeric(candidates["hardware_complexity"], errors="coerce")
    candidates = candidates.dropna(subset=["hardware_complexity"])

    rows = []
    for (key, seed), group in candidates.groupby(["key", "seed"], sort=True):
        # A method must appear exactly once for the comparison to remain paired.
        counts = group["method"].value_counts()
        if set(counts.index) != set(METHODS) or not (counts == 1).all():
            continue
        costs = group.set_index("method")["hardware_complexity"]
        low, high = float(costs.min()), float(costs.max())
        row = {
            "key": str(key),
            "seed": int(seed),
            "min_complexity": low,
            "max_complexity": high,
            "mean_complexity": float(costs.mean()),
            "absolute_range": high - low,
            "range_pct_of_min": 100 * (high - low) / low if low else float("nan"),
        }
        row.update({method: float(costs[method]) for method in METHODS})
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["range_pct_of_min", "key", "seed"], kind="stable").reset_index(drop=True)


def make_figure(matches: pd.DataFrame, output: Path, n: int = 4) -> None:
    top = matches.head(n)
    if top.empty:
        raise ValueError("no complete matched groups found")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    colors = {"b1_spectral": "#276FBF", "b1_mds": "#E07A1F", "b1_spring": "#2A9D6F"}
    x = range(len(METHODS))
    for _, row in top.iterrows():
        values = [row[m] for m in METHODS]
        label = f"{row['key']} seed {row['seed']} ({row['range_pct_of_min']:.3f}%)"
        ax.plot(x, values, marker="o", linewidth=1.6, alpha=0.85, label=label)
    ax.set_xticks(list(x), [LABELS[m] for m in METHODS])
    ax.set_ylabel("HAL hardware complexity (lower is better)")
    ax.set_title("Closest matched embedding runs by code and seed")
    ax.grid(axis="y", color="#d9dee5", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matches = matched_groups(args.input_csv)
    if matches.empty:
        raise SystemExit("no complete matched groups found")
    matches.to_csv(args.output_dir / "matched_embedding_costs.csv", index=False, float_format="%.9g")
    make_figure(matches, args.output_dir / "closest_matched_embedding_costs.png")
    print(f"complete matched groups: {len(matches)}")
    print(matches.head(10).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
