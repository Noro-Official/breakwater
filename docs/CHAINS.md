# Long bursts on a repetition code

A burst that lasts hundreds of rounds leaves a long record. A decoder that reads that record can work out which
measurements to trust. This page shows how to get labelled shots for testing such a decoder.

## Labelled shots in a few lines

```python
import breakwater_qec as bw
import stim
from breakwater_qec.impacts import ImpactDistribution, sample_impacts

circuit = stim.Circuit.generated("repetition_code:memory", distance=5, rounds=500,
                                 after_clifford_depolarization=4e-3, before_measure_flip_probability=4e-3)
burst = bw.Burst(x=0, y=0, length=0.5, tau=470, p_meas=0.4, checks_only=True)
where = ImpactDistribution(positions=[(1, 0), (3, 0), (5, 0), (7, 0)], onset=(0, 40))

batch = sample_impacts(circuit, burst, shots=4000, distribution=where, seed=1)
batch.save("chain.npz", circuit=circuit, burst=burst, cycle_time_us=1.1)
```

- Stim's repetition code works as it is: qubit q sits at (q, 0) and the checks are the odd qubits.
- `checks_only=True` makes check measurements unreliable and leaves the final data readout alone. Without `p_depol` and
  `p_phase`, the data qubits are untouched.
- `length` is the footprint in qubit spacings, and `tau` the decay time in rounds.
- Every shot has a burst of its own. The file holds the shots, the place, start round and strength of each burst, and the
  circuit. NumPy alone can read it.

[`examples/10_bursts_on_a_chain.py`](https://github.com/Noro-Official/breakwater/blob/main/examples/10_bursts_on_a_chain.py)
adds burst-free shots and the answers of two decoders.

## What it does not settle

Breakwater's fit of [Google's 2024 bursts](WILLOW_2024.md) gives their footprint and decay time. It does not give their
strength, or say whether they strike checks, data qubits or both. Try both kinds.
