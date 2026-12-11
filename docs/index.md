# Breakwater

**What happens to your quantum code when a particle hits the chip?**

Breakwater simulates, measures and mitigates spatially correlated burst errors (cosmic rays, radioactivity and
other impacts) in quantum error correction. It works with the tools QEC researchers already use:
[Stim](https://github.com/quantumlib/Stim) circuits, [PyMatching](https://github.com/oscarhiggott/PyMatching)
decoders and placed code layouts such as those from MIT EQuS's [HAL](https://github.com/EQuS/HAL).

[Try it in Colab](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_quickstart.ipynb){ .md-button .md-button--primary }
[Getting started](GETTING_STARTED.md){ .md-button }
[Use with Stim and PyMatching](STIM.md){ .md-button }

```bash
pip install "breakwater-qec[open]"
```

```python
import stim
from breakwater_qec.stim_burst import Burst, failure_rates

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=20,
                                 after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
burst = Burst(x=5, y=5, onset=5, length=2.5, tau=10, p_depol=0.08, p_phase=0.08)
print(failure_rates(circuit, burst, shots=4000))   # D0 (burst-blind), F (told the burst), quiet
```

## What you can do with it

- **Add bursts to any Stim circuit** with qubit coordinates: relaxation, phase and measurement errors that
  decay in space and time, from presets sourced to published device measurements. [Guide](BURSTS.md)
- **Find and fit bursts in recorded detection events**, with a false-alarm-controlled threshold, and get a
  calibrated burst model back. [Guide](BURSTS.md)
- **Decode with burst knowledge**: reweight a once-built matching model per candidate burst, 50 to 100 times
  faster than rebuilding Stim's error model. `bw.burst_matching` and `bw.BurstAwareMatching` drop into an
  existing PyMatching or sinter loop. [Use with Stim](STIM.md)
- **Score layouts and decoders** on a frozen open benchmark. [Benchmark](BENCHMARK.md)
- **Screen code layouts for burst exposure** (HAL-RISE): the chip area where one impact erases a logical
  operator. [HAL-RISE](projects/HAL_RISE.md)
- **Decide under uncertain physics**: whether a design choice holds across plausible burst models, and which
  measurement would settle it. [Getting started](GETTING_STARTED.md)

!!! note "What the evidence shows"
    Every recommendation is a simulation result under stated burst models; none has been validated on
    hardware. Static exposure is a geometric screen, not a logical error rate: in the first circuit-level
    check of a HAL-RISE layout pair, the lower-exposure layout helped only when the decoder was told about
    the burst. The [research status](RESEARCH.md) page lists what replicated and what did not.

## Cite

Use the repository's `CITATION.cff` (GitHub's "Cite this repository" button) and the PACER paper,
[arXiv:2611.14583](https://arxiv.org/abs/2611.14583).
