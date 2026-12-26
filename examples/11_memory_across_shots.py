"""Bursts that outlast a shot: let the decoder remember the shots before this one.

A burst that fades over hundreds of rounds covers many shots. BurstAwareDecoder looks at each on its own; StreamDecoder
carries the evidence from one to the next. Simulated, a few seconds.

    python examples/11_memory_across_shots.py
"""

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.stim_burst import add_burst

ROUNDS, SHOTS, QUIET, RECORDS = 9, 30, 5, 1000
circuit = stim.Circuit.generated(
    "surface_code:rotated_memory_x", distance=3, rounds=ROUNDS,
    after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3,
)  # fmt: skip

# Many records of 30 consecutive shots. After five ordinary shots, a burst of phase errors that fades over 470 rounds.
burst = bw.Burst(x=3, y=3, onset=QUIET * ROUNDS, length=2.5, tau=470, p_phase=0.05)
events, truth = [], []
for i in range(SHOTS):
    c = add_burst(circuit, burst.shifted(i * ROUNDS)) if i >= QUIET else circuit
    x, y = c.compile_detector_sampler(seed=i).sample(RECORDS, separate_observables=True)
    events.append(x), truth.append(y)
events, truth = np.stack(events, 1), np.stack(truth, 1)  # records x shots x detectors

decoder = bw.StreamDecoder(circuit)

# On a device, first show it ordinary shots, in order: its noise is never exactly the model's.
decoder.calibrate(circuit.compile_detector_sampler(seed=99).sample(40_000))


def failures(predictions):
    return (np.asarray(predictions).reshape(truth.shape) != truth).any(2)[:, QUIET:].mean()


flat = events.reshape(-1, circuit.num_detectors)
print(
    f"PyMatching, correlated       {failures(decoder.single.quiet.decode_batch(flat)):.2%} of burst shots fail"
)
print(f"Breakwater, shot by shot     {failures(decoder.single.decode_batch(flat)):.2%}")
print(f"StreamDecoder                {failures(decoder.decode_batch(events)):.2%}")
seen = (decoder.last_choice >= 0).mean(0)
print(
    "share of bursts recognised after 1, 2, 3, 5 shots:",
    *(f"{seen[QUIET + k - 1]:.0%}" for k in (1, 2, 3, 5)),
)

# One record at a time, as shots arrive: memory carries over between calls.
decoder.reset()
for shot in events[0]:
    decoder.decode_batch(shot[None])
print("the last shot was decoded with:", decoder.locate_last())
