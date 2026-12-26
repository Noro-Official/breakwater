# If you work on lattice surgery or compilers

A burst during a lattice-surgery CNOT can destroy the record of the ZZ parity. The parity itself survives, and can be
measured again until the XX merge starts. Waiting alone does not bring it back.

**See that for yourself:**

```bash
breakwater hold recover -d 5
```

**Plan a hold:** how long to keep the merge open, what it costs, and whether your case was tested.

```bash
breakwater hold plan -d 15
```

**Build the gate**, with a longer merge or a second one:

```python
from breakwater_qec import operations as ops

held = ops.cnot(9, hold=50)
again = ops.cnot(9, gap=41, merge_again=9)
```

**Decide during the gate** whether a burst is real, from detection events alone or with a sensor's alert:

```python
from breakwater_qec import hold

controller = hold.Controller(hold.Plan(distance=9), rate=1e-3)
```

In simulation at d = 9 this kept about 70% of the benefit of always holding, while delaying 1% of burst-free gates or
fewer. A real machine needs far fewer false delays than were tested.

More: [holding, merging again and the controller](../HOLD.md) · [the results](../results/hold_policy.md) ·
[theory](../THEORY.md) · [the evidence and its limits](../EVIDENCE.md)
