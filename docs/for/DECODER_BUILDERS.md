# If you build or compare decoders

**Use it in place of PyMatching.** No settings, and it is not told anything about the burst.

```python
import breakwater_qec as bw

decoder = bw.BurstAwareDecoder(circuit)          # a stim.Circuit, a .stim file, an error model or a Deltakit circuit
predictions = decoder.decode_batch(shots)
```

**Put it in a sinter run** by name, next to the decoders you already compare:

```python
from breakwater_qec.sinter_decoders import decoders

sinter.collect(
    num_workers=4,
    max_shots=100_000,
    tasks=tasks,
    decoders=["pymatching", "breakwater-burst-aware"],
    custom_decoders=decoders(),
)
```

**Wrap your own decoder.** `decoder=` takes a sinter-style decoder or a function from an error model to a decoder, and
Breakwater reweights it for each candidate burst.

**Test your decoder on bursts.** Put published bursts on top of your own noise:

```python
noisy = bw.add_bursts(circuit, preset="sycamore_2022")
```

**Does your decoder use the measurement history?** [Long bursts on a repetition code](../CHAINS.md) has labelled shots in a
few lines.

**Compare in public.** The [leaderboard](https://github.com/Noro-Official/breakwater/blob/main/leaderboard/README.md) has
fixed shots with sealed answers. You send predictions, not code.

More: [which decoder to use, accuracy, speed and false alarms](../DECODERS.md) ·
[Stim, PyMatching and sinter](../STIM.md) · [open problems](https://github.com/Noro-Official/breakwater/issues)
