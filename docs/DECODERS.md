# Decoders: which to use, and how they compare

| Your situation | Use |
|---|---|
| Any code, nothing tells you a burst hit | `bw.BurstAwareDecoder(circuit)` |
| Surface or repetition code, a sensor or monitor tells you where and when | `bw.burst_matching(circuit, at=, onset=, ...)` |
| Best accuracy on a surface code, speed does not matter | `bw.BurstAwareDecoder(circuit, decoder="tesseract", ...)` |
| Color code | The same call uses Tesseract if installed; burst awareness adds little there (below) |
| Large qLDPC code | `decoder="bposd"`; no gain from burst awareness has been shown yet (below) |
| Decoding while the shot is still running | `breakwater_qec.windowed.WindowedDecoder(circuit, ...)` |
| Only a detector error model, no circuit | Any of these, given the error model: approximate |
| Your own decoder | `decoder=` a sinter-style decoder, or a function from an error model to a decoder |

```python
import breakwater_qec as bw

dec = bw.BurstAwareDecoder(circuit)                                             # no settings

template = bw.Burst(x=0, y=0, length=2.5, tau=10, p_depol=0.05)                # or preset="willow"
dec = bw.BurstAwareDecoder(color_code_circuit, decoder="tesseract", burst=template)
predictions = dec.decode_batch(shots)

bw.engines.configured("bposd", max_iter=100, osd_order=10)                     # pass as decoder= to tune
```

`pip install "breakwater-qec[bposd]"` or `[tesseract]` adds the engine.

## Surface code

Logical failure per shot under one burst, with 95% intervals. Background noise is 10⁻³, and shots are pooled
over three impact points. Only the reference is told where and when the burst hit. "No settings" is
`bw.BurstAwareDecoder(circuit)`, which is not told anything about the burst.

| d | burst strength | PyMatching | PyMatching, correlated | **Breakwater, no settings** | Breakwater, told the kind of burst | same, 2% false alarms | told the burst (reference) |
|---|---|---|---|---|---|---|---|
| 5 | 0.02 | 0.1% (0.078–0.13) | 0.065% (0.048–0.089) | 0.06% (0.043–0.083) | 0.065% (0.048–0.089) | 0.065% (0.048–0.089) | 0.0667% (0.049–0.091) |
| 5 | 0.05 | 0.577% (0.52–0.64) | 0.4% (0.35–0.45) | 0.385% (0.34–0.44) | 0.37% (0.32–0.42) | 0.313% (0.27–0.36) | 0.253% (0.22–0.3) |
| 5 | 0.1 | 2.62% (2.5–2.8) | 1.95% (1.8–2.1) | 1.6% (1.5–1.7) | 1.53% (1.4–1.6) | 1.29% (1.2–1.4) | 1.22% (1.1–1.3) |
| 7 | 0.02 | 0.0117% (0.0081–0.017) | 0.00333% (0.0017–0.0066) | 0.00417% (0.0023–0.0077) | 0.00333% (0.0017–0.0066) | 0.00208% (0.00089–0.0049) | 0.00208% (0.00089–0.0049) |
| 7 | 0.05 | 0.0725% (0.063–0.084) | 0.0413% (0.034–0.05) | 0.0392% (0.032–0.048) | 0.035% (0.028–0.043) | 0.02% (0.015–0.027) | 0.02% (0.015–0.027) |
| 7 | 0.1 | 0.546% (0.51–0.58) | 0.335% (0.31–0.36) | 0.211% (0.19–0.23) | 0.182% (0.16–0.2) | 0.149% (0.13–0.17) | 0.143% (0.13–0.16) |
| 9 | 0.02 | 0.00167% (0.00065–0.0043) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) |
| 9 | 0.05 | 0.00625% (0.0038–0.01) | 0.00292% (0.0014–0.006) | 0.00292% (0.0014–0.006) | 0.00292% (0.0014–0.006) | 0.000833% (0.00023–0.003) | 0.000417% (7.4e-05–0.0024) |
| 9 | 0.1 | 0.0804% (0.07–0.093) | 0.0346% (0.028–0.043) | 0.0167% (0.012–0.023) | 0.0133% (0.0094–0.019) | 0.0108% (0.0074–0.016) | 0.0112% (0.0077–0.016) |

- **The baseline to beat is correlated PyMatching**, which is one keyword away in PyMatching.
- **With no settings, Breakwater's gain grows with burst strength and distance.** For the strongest burst here it
  has 1.2 times fewer failures at d = 5, 1.6 times at d = 7 and 2.1 times at d = 9.
- **For weaker bursts there is no resolved gain** with the default settings.
- Naming the kind of burst adds a little. Allowing more false alarms adds more, at a cost explained next.

## False alarms

A decoder that sometimes mistakes ordinary noise for a burst makes ordinary shots slightly worse, and on a real
device nearly all shots are ordinary. `quiet_switch_rate` sets how often that may happen. At d = 5, on the same
4 million burst-free shots and 200,000 shots with a burst of strength 0.1 at a random place and time:

| false-alarm rate | failures, no burst | failures, burst | pays off if this share of shots has a burst |
|---|---|---|---|
| burst-blind (PyMatching, correlated) | 491 | 2,815 | – |
| 2%, the default before 0.15 | 758 | 2,072 | 1.8% |
| 0.1% | 533 | 2,297 | 0.4% |
| **0.01%, the default** | 503 | 2,487 | 0.2% |

At 0.01% the cost on ordinary shots is too small to resolve here (12 more failures than 491), so its last figure is
only a rough one.

**Is that worth it on your device?** In Google's 2022 Sycamore experiment a burst came about every ten seconds and
lasted about 25 ms, so about 0.25% of the time was affected. That is close to the last column. On newer chips
bursts are far rarer, and an untriggered decoder buys little on average. There the case for it is the rare shot
that must not fail, or a trigger: `bw.burst_matching` with a sensor has no false alarms of its own.

Raise the rate, to 0.02 for example, when many of your shots contain a burst, as in a simulation.

Tesseract searches for the most likely error directly and is far slower. On 9,000 shots at d = 5, with Breakwater
told the kind of burst and set to 2% false alarms:

| d | burst strength | PyMatching, correlated | **Breakwater** | told the burst (reference) | Tesseract | **Breakwater, Tesseract** |
|---|---|---|---|---|---|---|
| 5 | 0.1 | 2.02% (1.8–2.3) | 1.43% (1.2–1.7) | 1.32% (1.1–1.6) | 1.73% (1.5–2) | 1.17% (0.96–1.4) |

Breakwater's matching does at least as well here as a Tesseract that knows nothing about bursts, at 0.2 ms per
shot instead of 29 ms. Burst awareness improves Tesseract too.

## Color code

Distance 5, 6,000 shots, with Breakwater told the kind of burst and set to 2% false alarms:

| d | burst strength | BP+OSD | **Breakwater, BP+OSD** | Tesseract | **Breakwater, Tesseract** | Tesseract, told (reference) |
|---|---|---|---|---|---|---|
| 5 | 0.05 | 6.25% (5.7–6.9) | 4.37% (3.9–4.9) | 0.683% (0.5–0.93) | 0.583% (0.42–0.81) | 0.567% (0.41–0.79) |

Burst awareness clearly helps BP+OSD (30 iterations, order 0), but **Tesseract without it is still about six times
better**. Whether burst awareness helps Tesseract here is not resolved. Matching is refused on color codes: see
[STIM.md](STIM.md#circuits-matching-cannot-decode).

## qLDPC code

The [[72,12,6]] bivariate bicycle code with a simple syndrome schedule, 6,000 shots at background noise
5 × 10⁻⁴, again at 2% false alarms:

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

Burst strength 0.1 at the centre of the patch, 40,000 shots, no settings, one core of a 2.1 GHz Xeon:

| d | decoder | failure under the burst | µs per round, burst | µs per round, quiet |
|---|---|---|---|---|
| 3 | PyMatching, correlated | 9.37% (9.1–9.7) | 0.44 | 0.05 |
| 3 | BurstAwareMatching | 9.3% (9–9.6) | 0.99 | 0.22 |
| 3 | WindowedDecoder, no burst model | 9.34% (9.1–9.6) | 0.66 | 0.089 |
| 3 | WindowedDecoder | 9.28% (9–9.6) | 0.9 | 0.18 |
| 5 | PyMatching, correlated | 3.16% (3–3.3) | 1.6 | 0.22 |
| 5 | BurstAwareMatching | 2.49% (2.3–2.6) | 5.8 | 0.88 |
| 5 | WindowedDecoder, no burst model | 3.4% (3.2–3.6) | 2.9 | 0.42 |
| 5 | WindowedDecoder | 2.84% (2.7–3) | 3.4 | 0.58 |
| 7 | PyMatching, correlated | 0.542% (0.48–0.62) | 2.1 | 0.51 |
| 7 | BurstAwareMatching | 0.347% (0.29–0.41) | 15 | 2.1 |
| 7 | WindowedDecoder, no burst model | 0.615% (0.54–0.7) | 5.7 | 1.5 |
| 7 | WindowedDecoder | 0.412% (0.35–0.48) | 7.2 | 1.3 |
| 9 | PyMatching, correlated | 0.0575% (0.038–0.086) | 3.1 | 1 |
| 9 | BurstAwareMatching | 0.015% (0.0069–0.033) | 32 | 4.7 |
| 9 | WindowedDecoder, no burst model | 0.0475% (0.03–0.074) | 8.4 | 2.2 |
| 9 | WindowedDecoder | 0.02% (0.01–0.039) | 12 | 2.9 |

| d | window, commit (rounds) | live: µs to close a window, median / 99% / max |
|---|---|---|
| 3 | 6, 3 | 5 / 32 / 66 |
| 5 | 10, 5 | 16 / 157 / 295 |
| 7 | 14, 7 | 33 / 272 / 499 |
| 9 | 18, 9 | 72 / 407 / 593 |

- **It keeps part of the burst gain** while using only past rounds. It is less accurate than
  `BurstAwareMatching`, which sees the whole shot and matches exactly.
- **It is up to 3 times faster** than `BurstAwareMatching` under a burst, and slower than plain correlated
  PyMatching, which does no burst search.
- **It is not real-time on a CPU during a burst.** At a 1 µs cycle a decoder must average under 1 µs per round.
  This one does so at d = 3, and at d = 5 between bursts, but not at d = 5 or above while a burst lasts. Use it to
  study round-by-round decoding, or as a reference for a hardware version.

## Reproduce

```bash
pip install "breakwater-qec[open,bposd,tesseract]"
python benchmarks/baselines/run.py --out results.json            # about an hour on 2 cores
python benchmarks/baselines/false_alarms.py --out alarms.json    # about 10 minutes
python benchmarks/baselines/windowed.py --out windowed.json      # a few minutes
```

The stored results are in `benchmarks/baselines/`: `surface.json`, `false_alarms.json`, `color_qldpc.json`,
`tesseract.json` (the two larger Tesseract runs) and `windowed.json`.
