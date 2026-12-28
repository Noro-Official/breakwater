# Breakwater

**Simulate, detect and mitigate particle-impact burst errors in quantum error correction.**

[![CI](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml/badge.svg)](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml)
[![Docs](https://github.com/Noro-Official/breakwater/actions/workflows/docs.yml/badge.svg)](https://noro-official.github.io/breakwater/)
[![PyPI](https://img.shields.io/pypi/v/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![Python](https://img.shields.io/pypi/pyversions/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Noro-Official/breakwater/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991551.svg)](https://doi.org/10.5281/zenodo.24991551)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_quickstart.ipynb)

Cosmic rays and other particles that hit a superconducting chip cause bursts of errors across many qubits at once.
Most quantum error correction tools assume errors are independent, so they miss this. Breakwater adds the bursts to
your [Stim](https://github.com/quantumlib/Stim) circuits, finds them in recorded data, and decodes around them.

<p align="center">
  <img src="https://raw.githubusercontent.com/Noro-Official/breakwater/main/docs/assets/burst_overview.png" alt="Detection-event fraction of a d = 7 surface code with and without a particle impact, and logical failure rate against code distance for a standard and a burst-informed decoder" width="88%">
</p>

<sub><b>a</b>, Detection events per round of a d = 7 surface-code memory after one simulated impact at round
10, against the same circuit without it. <b>b</b>, Logical failure rate of that impact for d = 3 to 9 under
burst-blind correlated matching and a reference decoder told the burst. Regenerate with
<code>python docs/assets/make_readme_figure.py</code>.</sub>

## Try it

```bash
pip install "breakwater-qec[open]"
breakwater evaluate my_circuit.stim      # would burst-aware decoding help this circuit?
```

Already using [PyMatching](https://github.com/oscarhiggott/PyMatching)? Change one line:

```python
import breakwater_qec as bw

matcher = bw.BurstAwareDecoder(circuit)          # instead of pymatching.Matching.from_detector_error_model(dem)
predictions = matcher.decode_batch(shots)        # the same
```

Or open it in [Colab](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_use_with_stim.ipynb).
It needs Python 3.11 or newer, on Linux, macOS or Windows.

## How much it helps

Logical failures per shot when a strong simulated burst hits a surface code. The decoder is not told that a burst
happened, or where or when.

| distance | PyMatching, correlated | Breakwater | fewer failures |
|---|---|---|---|
| 5 | 1.95% | 1.47% | 1.3 times |
| 7 | 0.335% | 0.179% | 1.9 times |
| 9 | 0.0346% | 0.0112% | 3.1 times |

**The gain depends on when the errors land.** The table puts a burst's errors at the start of each round. Spread them evenly
through the round and the gain is smaller: 8% fewer failures than PyMatching at d = 5 and 16% fewer at d = 7, on random strong bursts.
Up to version 0.16 there was no gain at all in that case. Which case is nearer to a real chip is not known.
[Numbers](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md#when-in-the-round-errors-land).

The burst here is strong and fades within about a dozen rounds, faster than the bursts measured on Google's chips. Short
bursts of strength 0.05 or less show no measurable gain, and color and qLDPC codes little or none so far. On
ordinary shots it matches PyMatching to within what 4 million shots can show (d = 5), in 1.2 to 1.7 times the time.

If you can wait longer, `bw.BurstAwareDecoder(circuit, recheck="tesseract")` gives the few uncertain shots to a slower
decoder. At distance 5 that removed another 18% of burst failures and about half of the ordinary ones.
[Details](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md#recheck).

**On real data:** in Google's public 2024 archive of 20 billion error-correction rounds, it
[found ten bursts](https://github.com/Noro-Official/breakwater/blob/main/docs/WILLOW_2024.md), against six published, with a decay time inside the published range. It was not
told where they were. Its search window was chosen beforehand to suit bursts of the published size and decay. Its decoding
gains have been shown only in simulation. [What the evidence shows, and does not](https://github.com/Noro-Official/breakwater/blob/main/docs/EVIDENCE.md).

Check the numbers on this page yourself with one command from a clone:

```bash
python scripts/reproduce.py              # a few minutes; --full takes about an hour
```

## Where to go next

| You | Start here |
|---|---|
| build or compare decoders | [Decoders](https://github.com/Noro-Official/breakwater/blob/main/docs/for/DECODER_BUILDERS.md) |
| run a device, or have recorded data | [Experiments](https://github.com/Noro-Official/breakwater/blob/main/docs/for/EXPERIMENTALISTS.md) |
| work on lattice surgery or compilers | [Lattice surgery](https://github.com/Noro-Official/breakwater/blob/main/docs/for/LATTICE_SURGERY.md) |
| want everything | [Documentation](https://noro-official.github.io/breakwater/), [all features](https://github.com/Noro-Official/breakwater/blob/main/docs/FEATURES.md) |

**Think your decoder does better?** Enter the [burst-decoding leaderboard](https://github.com/Noro-Official/breakwater/blob/main/leaderboard/README.md).

## Help, contributing and citing

Ask anything in the [issues](https://github.com/Noro-Official/breakwater/issues), including "does this work for my
setup?". [CONTRIBUTING.md](https://github.com/Noro-Official/breakwater/blob/main/CONTRIBUTING.md) explains how to make a change, and [SECURITY.md](https://github.com/Noro-Official/breakwater/blob/main/SECURITY.md) how to report a
vulnerability. To cite Breakwater, use [CITATION.cff](https://github.com/Noro-Official/breakwater/blob/main/CITATION.cff) and the PACER paper,
[arXiv:2611.14583](https://arxiv.org/abs/2611.14583).

MIT licence. Published burst measurements keep [their own terms](https://github.com/Noro-Official/breakwater/blob/main/docs/LICENSES.md).
