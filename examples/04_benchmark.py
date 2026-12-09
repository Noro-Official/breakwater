"""Score your own protection layout on the burst-robustness benchmark (quick tier, one scenario).

    python examples/04_benchmark.py

A layout policy takes an annotated lattice-surgery operation and a budget, and returns the ancillas to
harden. This one hardens the budget's worth of ancillas closest to the middle of the chip.
"""

import math

from breakwater_qec.open_model import benchmark


def centre_policy(op, budget):
    xy = {q: op.coordinates[q] for q in op.protectable}
    cx = sum(x for x, _ in xy.values()) / len(xy)
    cy = sum(y for _, y in xy.values()) / len(xy)
    return sorted(xy, key=lambda q: math.hypot(xy[q][0] - cx, xy[q][1] - cy))[:budget]


if __name__ == "__main__":
    import sys

    sys.modules.setdefault("examples_centre", sys.modules[__name__])
    benchmark.TIERS["quick"] = {"d": 3, "w": 1, "events": 8, "shots": 256, "quiet_shots": 20000}
    r = benchmark.run("examples_centre:centre_policy", "bench_example", "quick", "dev", ["cnot_central"])
    s = r["scenarios"]["cnot_central"]["score"]
    for arm in ("submission", "typed", "shallow"):
        print(
            f"{arm:>10}: removes {s[arm]['removed']:.2f} of the burst excess ({s[arm]['lo']:.2f} to {s[arm]['hi']:.2f})"
        )
