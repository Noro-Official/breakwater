"""Bursts in qubit-array monitoring data: per-qubit error traces and muon-detector times, no QEC needed.

Replace the synthetic record with your own: `monitoring.load("run.npz", sensors="muon.txt")`, where run.npz
holds `flips` (rounds x qubits, 0/1), `coords_mm` and `round_time_s`. See docs/MONITORING.md.
"""

from breakwater_qec import monitoring
from breakwater_qec.stim_burst import failure_rates

# A record shaped like Li et al. 2025: 30 qubits at 1 mm, 5.6 us rounds, about 21 us recovery, a muon
# detector that sees a quarter of the bursts.
rec = monitoring.synthetic(duration_s=1.0, bursts=6, seed=2)
cat = monitoring.find(rec)
print(cat.report())

# The catalogue as a burst in a d = 5 surface-code memory with a 1 us cycle and coordinates 0.5 mm apart.
import stim  # noqa: E402

circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x",
    distance=5,
    rounds=30,
    after_clifford_depolarization=1e-3,
    before_measure_flip_probability=1e-3,
)
burst = cat.to_burst(cycle_time_s=1e-6, mm_per_unit=0.5, x=5, y=5, onset=5)
print(
    f"burst in circuit units: tau {burst.tau:.1f} rounds, length {burst.length:.1f} units, p_depol {burst.p_depol:.3f}"
)
# D0: matching that ignores the burst; F: the reference told the burst. Bursts this strong near the patch
# fail about half the shots of a d = 5 memory either way.
print(failure_rates(circuit, burst, shots=2000))
