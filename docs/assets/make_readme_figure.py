"""Regenerate docs/assets/burst_overview.png, the figure at the top of the README.

    python docs/assets/make_readme_figure.py

(a) Detection-event fraction per round of a d = 7 rotated surface-code memory with one particle impact at
round 10 (Breakwater's burst injected into a standard Stim circuit), against the same circuit without it.
(b) Logical failure rate of the same impact for d = 3 to 9 under burst-blind correlated matching (D0) and a
reference decoder told the burst (F).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import stim

from breakwater_qec.stim_burst import Burst, add_burst, failure_rates

OUT = Path(__file__).with_name("burst_overview.png")
plt.rcParams.update(
    {"font.size": 9, "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False}
)
BLUE, ORNG, GREY = "#2e6db4", "#d9662b", "#9a9a9a"


def memory(d: int, rounds: int) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
        after_reset_flip_probability=1e-3,
    )


def per_round_fraction(c: stim.Circuit, rounds: int, shots: int) -> np.ndarray:
    det = c.compile_detector_sampler(seed=1).sample(shots)
    coords = c.get_detector_coordinates()
    t = np.array([int(coords[i][2]) for i in range(c.num_detectors)])
    return np.array([det[:, t == r].mean() for r in range(rounds)])


fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 2.9), gridspec_kw={"wspace": 0.32})
fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.17)

d, rounds = 7, 40
burst = Burst(x=d, y=d, onset=10, length=3.0, tau=8, p_depol=0.08, p_phase=0.08)
quiet = memory(d, rounds)
hit = add_burst(quiet, burst)
r = np.arange(rounds)
a.plot(r, per_round_fraction(quiet, rounds, 4000), color=GREY, lw=1.2, label="no impact")
a.plot(r, per_round_fraction(hit, rounds, 4000), color=ORNG, lw=1.4, label="impact at round 10")
a.axvline(10, color="black", lw=0.6, ls=(0, (3, 2)))
a.set_xlabel("QEC round")
a.set_ylabel("Detection-event fraction")
a.legend(frameon=False, loc="upper right")
a.text(-0.16, 1.03, "a", transform=a.transAxes, fontsize=12, fontweight="bold")

ds = [3, 5, 7, 9]
d0, f = [], []
for dd in ds:
    res = failure_rates(
        memory(dd, 30), Burst(x=dd, y=dd, onset=10, length=3.0, tau=8, p_depol=0.08, p_phase=0.08), 4000
    )
    d0.append(res["D0"])
    f.append(res["F"])
b.plot(ds, d0, "o-", color=ORNG, lw=1.2, ms=5, label="burst-blind (correlated matching)")
b.plot(ds, f, "s-", color=BLUE, lw=1.2, ms=5, label="told the burst (reference)")
b.set_yscale("log")
b.set_xticks(ds)
b.set_xlabel("Code distance d")
b.set_ylabel("Logical failure rate")
b.legend(frameon=False, loc="lower left")
b.text(-0.16, 1.03, "b", transform=b.transAxes, fontsize=12, fontweight="bold")
fig.savefig(OUT, dpi=200)
print(OUT, dict(zip(ds, d0, strict=True)), dict(zip(ds, f, strict=True)))
