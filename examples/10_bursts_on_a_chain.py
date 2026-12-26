"""Labelled bursts on a repetition code, for testing a decoder that uses the measurement history.

    pip install "breakwater-qec[open]"
    python 10_bursts_on_a_chain.py

Every shot gets a burst of its own, at a random place and time, that makes nearby check measurements unreliable and
leaves the data qubits alone. The shots, the labels and three decoders' answers go into one .npz file that needs only
NumPy to read. About a minute.
"""

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.impacts import ImpactDistribution, sample_impacts

D, ROUNDS, CYCLE_US = 5, 500, 1.1

circuit = stim.Circuit.generated(
    "repetition_code:memory",
    distance=D,
    rounds=ROUNDS,
    after_clifford_depolarization=4e-3,
    before_measure_flip_probability=4e-3,
    after_reset_flip_probability=4e-3,
    before_round_data_depolarization=4e-3,
)

# Qubit q sits at (q, 0) and the checks are the odd ones. The decay time is the one fitted to Google's 2024 data.
burst = bw.Burst(x=0, y=0, length=0.5, tau=517 / CYCLE_US, p_meas=0.4, checks_only=True)
checks = [(x, 0) for x in range(1, 2 * D - 2, 2)]
batch = sample_impacts(
    circuit, burst, shots=4000, seed=1, distribution=ImpactDistribution(positions=checks, onset=(0, 40))
)
quiet = circuit.compile_detector_sampler(seed=2).sample(4000, separate_observables=True)

blind = bw.burst_matching(circuit)  # correlated PyMatching: knows the background noise only
finder = bw.BurstAwareMatching(circuit, burst=burst)  # knows the kind of burst, not where or when

print(f"d = {D}, {ROUNDS} rounds. Logical failures per shot:")
answers = {}
for name, decoder in (("blind", blind), ("breakwater", finder)):
    answers[name] = decoder.decode_batch(batch.detectors)
    without = (decoder.decode_batch(quiet[0]) != quiet[1]).any(1).mean()
    print(f"  {name:<11} {batch.failures(answers[name]).mean():.2%} with a burst, {without:.2%} without")

found = finder.locate(batch.detectors)
right = np.mean(
    [c is not None and round(c.x) == round(x) for c, x in zip(found, batch.impacts["x"], strict=True)]
)
print(f"  breakwater points to the right check in {right:.0%} of the shots with a burst")

path = batch.save(
    "chain_d5.npz", circuit=circuit, burst=burst, predictions=answers, cycle_time_us=CYCLE_US, background=4e-3
)
data = np.load(path)
print(f"\nWrote {path}: " + ", ".join(f"{k} {data[k].shape}" for k in data.files if data[k].ndim))
