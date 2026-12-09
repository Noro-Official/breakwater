"""Find and measure bursts in a stream of detection events, then turn the fit into a burst model.

The detection events here are synthetic, with three bursts injected at known times and places, so the fit
can be checked against the truth. For real data, pass the experiment's circuit and an iterator over its
detection events (burst_fit.iter_b8 reads Stim's b8 files), or use `breakwater fit-bursts`.

    python examples/02_fit_bursts.py
"""

import stim

from breakwater_qec.burst_fit import FitConfig, fit, synthetic_stream, to_burst
from breakwater_qec.stim_burst import Burst

c = stim.Circuit.generated(
    "repetition_code:memory",
    distance=15,
    rounds=100,
    after_clifford_depolarization=1e-3,
    before_measure_flip_probability=1e-3,
)
c = (
    stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(c.num_qubits))) + c
)  # positions on a line
R = 101  # rounds per shot
truth = [
    Burst(x=x, y=0, onset=shot * R + 20, length=3.0, tau=40, p_depol=0.3)
    for x, shot in ((10, 400), (20, 1300), (14, 2200))
]

summary = fit(
    c,
    synthetic_stream(c, 3000, truth, chunk_shots=500, seed=3),
    FitConfig(context_after=600),
    cycle_time_s=1.1e-6,
)
print(f"bursts found: {summary['events']} (injected 3)")
print(
    f"pooled decay time: {summary['tau_pooled_rounds']:.1f} rounds (true 40), {summary['tau_pooled_us']:.0f} us"
)
print(f"median footprint decay length: {summary['length_units']['median']:.2f} units (true 3)")
for e, b in zip(summary["event_list"], truth):
    print(f"  burst at round {e['start']} (true {b.onset}), centre x = {e['centre'][0]:.1f} (true {b.x})")
print("calibrated model:", to_burst(summary, c, onset=10, shots=1000))
