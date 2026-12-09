"""Decode with a burst estimated from the syndrome, and compare with quiet matching and an oracle.

python examples/03_burst_aware_decoding.py
"""

import numpy as np
import stim

from breakwater_qec.burst_decode import BurstAwareDecoder, compare
from breakwater_qec.stim_burst import Burst

c = stim.Circuit.generated(
    "surface_code:rotated_memory_x",
    distance=5,
    rounds=20,
    after_clifford_depolarization=1e-3,
    before_measure_flip_probability=1e-3,
)
template = Burst(x=0, y=0, length=2.5, tau=10, p_depol=0.06, p_phase=0.06)  # position and onset are searched
decoder = BurstAwareDecoder(c, template, calibration_shots=5000)

rng = np.random.default_rng(0)
bursts = [
    Burst(
        **{
            **template.__dict__,
            "x": float(rng.uniform(0, 10)),
            "y": float(rng.uniform(0, 10)),
            "onset": float(rng.uniform(-5, 15)),
        }
    )
    for _ in range(6)
]
r = compare(c, template, bursts, shots=1000, decoder=decoder)
print(f"{r['candidates']} candidate bursts")
print("mean failure rate during bursts:", {k: round(v, 4) for k, v in r["mean"].items()})
print(f"share of the quiet-to-oracle gap closed: {r['gap_closed']:.0%}")
print("burst-free shots:", r["quiet"])
