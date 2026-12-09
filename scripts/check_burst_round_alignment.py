"""Report the first round at which a burst shows in detectors, for the two ways add_burst counts rounds.

    python scripts/check_burst_round_alignment.py

A burst with onset r should first fire detectors of round r (DetectorGrid's numbering). This prints that
round for a generated circuit (rounds counted from SHIFT_COORDS) and for its flattened form (counted from
detector times), at several onsets, on a noiseless circuit. Both columns should read the onset. Before the
fix of 25 Nov 2026 the SHIFT_COORDS mode read r + 1, and onset 0 read 1 in both (round 0's noise sat
before the initial resets). Nothing is changed by running it.
"""

import stim

from breakwater_qec.burst_fit import DetectorGrid
from breakwater_qec.stim_burst import Burst, add_burst


def first(circuit, burst, shots=400):
    g = DetectorGrid.from_circuit(circuit)
    det = add_burst(circuit, burst).compile_detector_sampler(seed=1).sample(shots)
    fired = det.any(0)
    rs = [r for r in range(g.rounds) if any(fired[d] for d in g.index[r] if d >= 0)]
    return min(rs) if rs else None


for name in ("surface_code:rotated_memory_x", "repetition_code:memory"):
    ideal = stim.Circuit.generated(name, distance=3, rounds=12)
    if name.startswith("repetition"):
        ideal = stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(ideal.num_qubits))) + ideal
    xy = [c[:2] for c in ideal.get_final_qubit_coordinates().values()]
    cx = sum(p[0] for p in xy) / len(xy)
    cy = sum(p[1] for p in xy) / len(xy) if len(xy[0]) > 1 else 0.0
    print(name)
    print("  onset | SHIFT_COORDS mode | flat (detector-time) mode")
    for onset in (0, 3, 7):
        b = Burst(x=cx, y=cy, onset=onset, length=2.0, tau=3.0, p_depol=0.3)
        print(f"  {onset:5d} | {first(ideal, b)!s:>17} | {first(ideal.flattened(), b)!s:>25}")
