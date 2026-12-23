# Decoders: which to use, and how they compare

| Your situation | Use |
|---|---|
| Surface or repetition code, nothing tells you a burst hit | `bw.BurstAwareMatching(circuit, ...)` |
| Surface or repetition code, a sensor or monitor tells you where and when | `bw.burst_matching(circuit, at=, onset=, ...)` |
| Best accuracy on a surface code, speed does not matter | `bw.BurstAwareDecoder(circuit, decoder="tesseract", ...)` |
| Color code | `decoder="tesseract"`; burst awareness adds little there (below) |
| qLDPC code | `decoder="bposd"`; no gain from burst awareness has been shown yet (below) |
| Decoding while the shot is still running | `breakwater_qec.windowed.WindowedDecoder(circuit, ...)` |
| Only a detector error model, no circuit | Any of these, given the error model: approximate |
| Your own decoder | `decoder=` a sinter-style decoder, or a function from an error model to a decoder |

```python
import breakwater_qec as bw

template = bw.stim_burst.Burst(x=0, y=0, length=2.5, tau=10, p_depol=0.05)     # or preset="..."
dec = bw.BurstAwareDecoder(color_code_circuit, decoder="tesseract", burst=template)
predictions = dec.decode_batch(shots)

bw.engines.configured("bposd", max_iter=100, osd_order=10)                     # pass as decoder= to tune
```

`pip install "breakwater-qec[bposd]"` or `[tesseract]` adds the engine.

## Surface code

Logical failure per shot under one burst, with 95% intervals. Background noise is 10⁻³, and shots are pooled
over three impact points. No decoder except the reference is told that, where or when a burst hit. Breakwater is
given the burst's true decay time, size and strength, which is the best case; [BURSTS.md](BURSTS.md) shows what
happens when they are wrong.

| d | burst strength | PyMatching | PyMatching, correlated | Breakwater, plain | **Breakwater** | told the burst (reference) |
|---|---|---|---|---|---|---|
| 5 | 0.02 | 0.1% (0.078–0.13) | 0.0683% (0.05–0.093) | 0.1% (0.078–0.13) | 0.0617% (0.045–0.085) | 0.0517% (0.036–0.073) |
| 5 | 0.05 | 0.567% (0.51–0.63) | 0.372% (0.33–0.42) | 0.462% (0.41–0.52) | 0.265% (0.23–0.31) | 0.225% (0.19–0.27) |
| 5 | 0.1 | 2.64% (2.5–2.8) | 2.08% (1.9–2.3) | 2.09% (1.9–2.3) | 1.45% (1.3–1.6) | 1.34% (1.2–1.5) |
| 7 | 0.02 | 0.0148% (0.01–0.021) | 0.00619% (0.0036–0.011) | 0.0124% (0.0084–0.018) | 0.00429% (0.0023–0.0081) | 0.00476% (0.0026–0.0088) |
| 7 | 0.05 | 0.0776% (0.067–0.09) | 0.0343% (0.027–0.043) | 0.0524% (0.043–0.063) | 0.0214% (0.016–0.029) | 0.0157% (0.011–0.022) |
| 7 | 0.1 | 0.557% (0.52–0.59) | 0.328% (0.3–0.36) | 0.338% (0.31–0.37) | 0.152% (0.13–0.17) | 0.132% (0.12–0.15) |
| 9 | 0.02 | 0.0019% (0.00074–0.0049) | 0.000952% (0.00026–0.0035) | 0.0019% (0.00074–0.0049) | 0.00143% (0.00049–0.0042) | 0.000952% (0.00026–0.0035) |
| 9 | 0.05 | 0.00619% (0.0036–0.011) | 0.00333% (0.0016–0.0069) | 0.00571% (0.0033–0.01) | 0.00143% (0.00049–0.0042) | 0.000952% (0.00026–0.0035) |
| 9 | 0.1 | 0.0805% (0.069–0.094) | 0.0371% (0.03–0.046) | 0.0433% (0.035–0.053) | 0.0186% (0.014–0.025) | 0.0148% (0.01–0.021) |

- **The baseline to beat is correlated PyMatching.** It is one keyword away in PyMatching, and it matches or
  beats Breakwater with plain matching. That is why correlated matching is Breakwater's default from 0.15.
- **Against that baseline, Breakwater's gain grows with burst strength and distance**: 1.4 times fewer failures
  at d = 5, and about 2 times fewer at d = 7 and d = 9, for the strongest burst here.
- **For weak bursts (0.02) there is no resolved gain** at any distance.

Tesseract searches for the most likely error directly and is far slower. On 9,000 shots at d = 5:

| d | burst strength | PyMatching, correlated | **Breakwater** | told the burst (reference) | Tesseract | **Breakwater, Tesseract** |
|---|---|---|---|---|---|---|
| 5 | 0.1 | 2.02% (1.8–2.3) | 1.43% (1.2–1.7) | 1.32% (1.1–1.6) | 1.73% (1.5–2) | 1.17% (0.96–1.4) |

Breakwater's matching does at least as well here as a Tesseract that knows nothing about bursts, at 0.2 ms per
shot instead of 29 ms. Burst awareness improves Tesseract too.

## Color code

Distance 5, 6,000 shots:

| d | burst strength | BP+OSD | **Breakwater, BP+OSD** | Tesseract | **Breakwater, Tesseract** | Tesseract, told (reference) |
|---|---|---|---|---|---|---|
| 5 | 0.05 | 6.25% (5.7–6.9) | 4.37% (3.9–4.9) | 0.683% (0.5–0.93) | 0.583% (0.42–0.81) | 0.567% (0.41–0.79) |

Burst awareness clearly helps BP+OSD (30 iterations, order 0), but **Tesseract without it is still about six times
better**. Whether burst awareness helps Tesseract here is not resolved. Matching is refused on color codes: see
[STIM.md](STIM.md#circuits-matching-cannot-decode).

## qLDPC code

The [[72,12,6]] bivariate bicycle code with a simple syndrome schedule, 6,000 shots at background noise 5 × 10⁻⁴:

| d | burst strength | BP+OSD | **Breakwater, BP+OSD** | BP+OSD, told (reference) |
|---|---|---|---|---|
| 6 | 0.1 | 0.5% (0.35–0.71) | 0.433% (0.3–0.63) | 0.45% (0.31–0.65) |

It runs, but **these counts show no resolved gain**, even for the decoder told the burst.

## Without the circuit

Given a `stim.DetectorErrorModel` whose detectors have coordinates, Breakwater infers where a burst would raise
errors from the shape of each error (`dem_burst`). This is approximate. On surface codes at d = 5 and 7, it
predicted the number of extra detection events within 5% for a relaxation burst and 13% for a phase and readout
burst. On 20,000 shots each, failures of the decoder told the burst were:

| burst | d | burst-blind | told, from the circuit | told, from the error model |
|---|---|---|---|---|
| relaxation | 5 | 0.54% | 0.27% | 0.27% |
| phase and readout | 5 | 10.5% | 7.4% | 8.1% |
| phase and readout | 7 | 2.2% | 1.1% | 1.2% |

On a color code it was clearly worse than the circuit: BP+OSD failed 8.8% of the time from the error model, 5.6%
from the circuit and 11.4% burst-blind.

## Round by round: `WindowedDecoder`

`WindowedDecoder` never looks ahead. It scores bursts as rounds arrive and decodes in overlapping windows, using
a compiled union-find decoder with a second pass for correlated errors. `push` feeds it one round at a time.

Burst strength 0.1 at the centre of the patch, 40,000 shots, one core of a 2.1 GHz Xeon:

| d | decoder | failure under the burst | µs per round, burst | µs per round, quiet |
|---|---|---|---|---|
| 3 | PyMatching, correlated | 9.37% (9.1–9.7) | 0.41 | 0.045 |
| 3 | BurstAwareMatching | 8.64% (8.4–8.9) | 1 | 0.12 |
| 3 | WindowedDecoder, no burst model | 9.34% (9.1–9.6) | 0.66 | 0.08 |
| 3 | WindowedDecoder | 8.79% (8.5–9.1) | 0.74 | 0.11 |
| 5 | PyMatching, correlated | 3.16% (3–3.3) | 1.2 | 0.19 |
| 5 | BurstAwareMatching | 2.05% (1.9–2.2) | 4.8 | 0.57 |
| 5 | WindowedDecoder, no burst model | 3.4% (3.2–3.6) | 2.9 | 0.4 |
| 5 | WindowedDecoder | 2.25% (2.1–2.4) | 3.1 | 0.49 |
| 7 | PyMatching, correlated | 0.542% (0.48–0.62) | 2.1 | 0.51 |
| 7 | BurstAwareMatching | 0.282% (0.24–0.34) | 13 | 1.7 |
| 7 | WindowedDecoder, no burst model | 0.615% (0.54–0.7) | 5.2 | 1 |
| 7 | WindowedDecoder | 0.372% (0.32–0.44) | 6.3 | 1.1 |
| 9 | PyMatching, correlated | 0.0575% (0.038–0.086) | 3 | 0.97 |
| 9 | BurstAwareMatching | 0.01% (0.0039–0.026) | 34 | 7 |
| 9 | WindowedDecoder, no burst model | 0.0475% (0.03–0.074) | 8.2 | 2.2 |
| 9 | WindowedDecoder | 0.0175% (0.0085–0.036) | 12 | 2.5 |

| d | window, commit (rounds) | live: µs to close a window, median / 99% / max |
|---|---|---|
| 3 | 6, 3 | 5 / 25 / 40 |
| 5 | 10, 5 | 14 / 102 / 138 |
| 7 | 14, 7 | 32 / 239 / 444 |
| 9 | 18, 9 | 82 / 403 / 594 |

- **It keeps most of the burst gain** while using only past rounds. It is less accurate than
  `BurstAwareMatching`, which sees the whole shot and matches exactly.
- **It is 1.4 to 3 times faster** than `BurstAwareMatching` under a burst, and slower than plain correlated
  PyMatching, which does no burst search.
- **It is not real-time on a CPU during a burst.** At a 1 µs cycle a decoder must average under 1 µs per round.
  This one does so at d = 3, and at d = 5 between bursts, but not at d = 5 or above while a burst lasts. Use it to
  study round-by-round decoding, or as a reference for a hardware version.

## Reproduce

```bash
pip install "breakwater-qec[open,bposd,tesseract]"
python benchmarks/baselines/run.py --out results.json          # about 25 minutes on 2 cores
python benchmarks/baselines/windowed.py --out windowed.json    # a few minutes
```

The stored results are in `benchmarks/baselines/`: `results.json`, `tesseract.json` (the two larger Tesseract
runs) and `windowed.json`.
