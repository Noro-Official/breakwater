"""Plot packed weight-table storage from the saved d=3 and d=7 profiles."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
datasets = [
    ("d=3, 12 rounds", HERE / "d3_weight_bank_profile.json"),
    ("d=7, 25 rounds", HERE / "d7_weight_bank_profile.json"),
]
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
for ax, (title, path) in zip(axes, datasets):
    profiles = json.loads(path.read_text(encoding="utf-8"))["profiles"]
    bits = [p["weight_bits"] for p in profiles]
    dense = [p["total_dense_storage_bytes"] / 1024 for p in profiles]
    sparse = [p["total_sparse_storage_bytes"] / 1024 for p in profiles]
    ax.plot(bits, dense, marker="o", label="Dense table bank")
    ax.plot(bits, sparse, marker="o", label="Sparse deltas")
    ax.set(title=title, xlabel="Integer weight width (bits)", ylabel="Packed storage (KiB)")
    ax.set_xticks(bits)
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
axes[0].legend(frameon=False)
fig.suptitle("Estimated storage for 48 location-and-age tables")
fig.savefig(HERE / "weight_storage_profile.png", dpi=180)
