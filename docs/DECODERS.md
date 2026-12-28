# Decoders: which to use, and how they compare

| Your situation | Use |
|---|---|
| Any code, nothing tells you a burst hit | `bw.BurstAwareDecoder(circuit)` |
| Surface or repetition code, a sensor or monitor tells you where and when | `bw.burst_matching(circuit, at=, onset=, ...)` |
| Better accuracy on a surface or repetition code, decoding recorded or simulated shots | `bw.BurstAwareDecoder(circuit, recheck="tesseract")` ([below](#recheck)) |
| Best accuracy on a surface code, speed does not matter | `bw.BurstAwareDecoder(circuit, decoder="tesseract", ...)` |
| Color code | The same call uses Tesseract if installed; burst awareness adds little there (below) |
| Shots taken one after another, bursts that outlast a shot | `bw.StreamDecoder(circuit)`: see [below](#memory-across-shots-streamdecoder) |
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
| 5 | 0.02 | 0.1% (0.078–0.13) | 0.065% (0.048–0.089) | 0.06% (0.043–0.083) | 0.0617% (0.045–0.085) | 0.0583% (0.042–0.081) | 0.0667% (0.049–0.091) |
| 5 | 0.05 | 0.577% (0.52–0.64) | 0.4% (0.35–0.45) | 0.368% (0.32–0.42) | 0.355% (0.31–0.41) | 0.28% (0.24–0.33) | 0.253% (0.22–0.3) |
| 5 | 0.1 | 2.62% (2.5–2.8) | 1.95% (1.8–2.1) | 1.47% (1.4–1.6) | 1.42% (1.3–1.5) | 1.26% (1.2–1.4) | 1.22% (1.1–1.3) |
| 7 | 0.02 | 0.0117% (0.0081–0.017) | 0.00333% (0.0017–0.0066) | 0.00375% (0.002–0.0071) | 0.00292% (0.0014–0.006) | 0.0025% (0.0011–0.0055) | 0.00208% (0.00089–0.0049) |
| 7 | 0.05 | 0.0725% (0.063–0.084) | 0.0413% (0.034–0.05) | 0.0333% (0.027–0.041) | 0.0308% (0.025–0.039) | 0.0238% (0.018–0.031) | 0.02% (0.015–0.027) |
| 7 | 0.1 | 0.546% (0.51–0.58) | 0.335% (0.31–0.36) | 0.179% (0.16–0.2) | 0.165% (0.15–0.18) | 0.147% (0.13–0.17) | 0.143% (0.13–0.16) |
| 9 | 0.02 | 0.00167% (0.00065–0.0043) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) | 0% (0–0.0016) |
| 9 | 0.05 | 0.00625% (0.0038–0.01) | 0.00292% (0.0014–0.006) | 0.00167% (0.00065–0.0043) | 0.000833% (0.00023–0.003) | 0.000833% (0.00023–0.003) | 0.000417% (7.4e-05–0.0024) |
| 9 | 0.1 | 0.0804% (0.07–0.093) | 0.0346% (0.028–0.043) | 0.0112% (0.0077–0.016) | 0.0133% (0.0094–0.019) | 0.0121% (0.0084–0.017) | 0.0112% (0.0077–0.016) |

- **The baseline to beat is correlated PyMatching**, which is one keyword away in PyMatching.
- **With no settings, Breakwater's gain grows with burst strength and distance.** For the strongest burst here it
  has 1.3 times fewer failures at d = 5, 1.9 times at d = 7 and 3.1 times at d = 9 (27 failures against 83).
- **For weaker bursts there is no resolved gain** with the default settings.
- Naming the kind of burst, or allowing more false alarms, adds a little at the larger distances. False alarms have
  a cost, explained next.

## When in the round errors land

On a chip a burst's errors arrive all through a round. How they are divided is not known for any device, so
`Burst.through_round` sets it: 0 puts them all at the start of the round, and 1 spreads them evenly over its layers (the TICKs of
the circuit). It covers `p_depol` and `p_phase`; readout flips stay at the measurements.

- **Simulating:** if you leave it unset, `add_bursts` puts every error at the start, as before.
- **Decoding:** if you leave it unset, a decoder that searches for bursts assumes 0.5.

Until 0.16 the decoder assumed 0, and then a burst spread evenly through the round gave no gain at all. Assuming 0.5 keeps
nearly all of the gain at 0 and gives a real one at 1. Here random bursts are simulated with three timings the decoder is not
told, with 400,000 shots a row at d = 5 and 250,000 at d = 7. The numbers are failures relative to correlated PyMatching (95%
intervals), so lower is better and 1 means no gain.

| simulated `through_round` | d | assumed 0 (up to 0.16) | **assumed 0.5 (now)** | told the burst (reference) |
|---|---|---|---|---|
| 0 | 5 | 0.77 (0.75–0.79) | **0.76 (0.74–0.78)** | 0.63 (0.61–0.66) |
| 0.4 | 5 | 0.89 (0.87–0.90) | **0.84 (0.82–0.85)** | 0.72 (0.69–0.75) |
| 1 | 5 | 1.05 (1.03–1.06) | **0.92 (0.91–0.94)** | 0.79 (0.76–0.80) |
| 0 | 7 | 0.54 (0.51–0.57) | **0.55 (0.52–0.58)** | 0.47 (0.43–0.51) |
| 0.4 | 7 | 0.73 (0.71–0.76) | **0.66 (0.64–0.69)** | 0.59 (0.56–0.61) |
| 1 | 7 | 1.02 (0.99–1.05) | **0.84 (0.80–0.88)** | 0.70 (0.65–0.73) |

- The default was picked on other bursts (`through_round_choose.json`). Searching over two timings at once did no better.
- **A check that shares no code with the decoder's model:** `within_round.py` places the errors itself, for the strong burst of the
  table above. Shared equally between a round's TICKs, it went from 1.04 to 0.91 times PyMatching's failures at d = 5, and from 1.08
  to 0.87 at d = 7.
- **`StreamDecoder` makes the same assumption.** On weaker bursts that outlast a shot, spread evenly, it went from 1.16 to 0.92 times
  PyMatching's failures at d = 5 and from 1.02 to 0.77 at d = 7.
- If you know the timing on your device, set it: `bw.Burst(..., through_round=0.8)`, or `preset=..., through_round=0.8`.
- With only an error model and no circuit, `through_round` has no effect: such a model does not say when in a round an error happens.
- This is simulation. An even spread and a start-of-round burst are two simple extremes, not measurements of a chip.

Scripts: `benchmarks/baselines/through_round.py` and `within_round.py`. The tables further down this page, on false alarms, rechecking,
memory across shots and windows, were measured before this change, with every error at the start of its round.

## False alarms

A decoder that sometimes mistakes ordinary noise for a burst makes ordinary shots slightly worse, and on a real
device nearly all shots are ordinary. `quiet_switch_rate` sets how often that may happen. At d = 5, on the same
4 million burst-free shots and 200,000 shots with a burst of strength 0.1 at a random place and time:

| false-alarm rate | failures, no burst | failures, burst | pays off if this share of shots has a burst |
|---|---|---|---|
| burst-blind (PyMatching, correlated) | 491 | 2,815 | – |
| 2% | 624 | 1,939 | 0.8% |
| 0.1% | 516 | 2,122 | 0.2% |
| **0.01%, the default** | 496 | 2,310 | 0.05% |

At 0.01% the cost on ordinary shots is too small to resolve here (5 more failures than 491), so its last figure is
only a rough one.

**Is that worth it on your device?** In Google's 2022 Sycamore experiment a burst came about every ten seconds and
lasted about 25 ms, so about 0.25% of the time was affected. That is above the last figure, so it would pay off there. On newer chips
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

## Recheck

Matching is nearly certain about most shots. `recheck="tesseract"` decodes only the ones it is unsure of again, with
Tesseract and the burst model already chosen for that shot. "Unsure" means the best different answer is almost as
likely: within `recheck_gap` (default 2) in log-likelihood. Bursts here have a random place, start, size, decay and
strength, drawn as in the leaderboard's tasks:

| d | shots | PyMatching, correlated | Breakwater | **with `recheck`** | fixed / broken | decoded again |
|---|---|---|---|---|---|---|
| 5 | 30,000 with a burst | 1,300 | 936 | **765** | 287 / 116 | 7.8% |
| 5 | 4 million without | 547 | 558 | **263** | 335 / 40 | 0.044% |
| 7 | 12,000 with a burst | 384 | 250 | **215** | 83 / 48 | 5.9% |
| 7 | 2 million without | 8 | 9 | 7 | 5 / 3 | 0.005% |

- **At d = 5 it fixes 18% of the failures under a burst and about half of those without one.** Matching that is told
  the burst exactly fails 790 times on the first row, so the recheck does better than that.
- **At d = 7 it fixes 14% under a burst.** Without a burst there are too few failures to tell.
- **It costs time.** At d = 5 an ordinary shot takes 37 µs on average instead of about 4, and a burst shot about 9 ms
  instead of 0.06 to 0.2. At d = 7 those are about 110 µs instead of 10, and 90 ms instead of 0.3 to 3. Use it on recorded or simulated shots, not in real time.
- A gap of 1 gives most of the gain, and 5 fixes little more for three to six times as many slow decodes.
- `decoder.last_rechecked` says which shots were decoded again. `recheck=` takes any engine that `decoder=` takes.
- It needs an observable that lies along a boundary, as in Stim's surface and repetition codes, and says so otherwise.

## Speed

Time per shot on one core of a shared 2.1 GHz Xeon, with no settings, for batches of 20,000 shots. In the burst columns
every shot has a burst of strength 0.1. Times on this machine vary by about 30% from run to run.

| d | setup | ordinary shots: PyMatching | Breakwater | burst shots: PyMatching | Breakwater, first batch | again |
|---|---|---|---|---|---|---|
| 3 | 0.4 s | 0.329 µs | 0.565 µs | 3.19 µs | 9.09 µs | 6.4 µs |
| 5 | 0.7 s | 2.42 µs | 3.13 µs | 15.9 µs | 97.3 µs | 46.2 µs |
| 7 | 2.6 s | 9.92 µs | 10.4 µs | 34.4 µs | 457 µs | 141 µs |
| 9 | 5 s | 27.1 µs | 36 µs | 87.9 µs | 967 µs | 452 µs |

- **On ordinary shots it takes about 1.2 to 1.7 times as long as PyMatching.** Both use correlated matching.
- **Shots with a burst cost far more**, mostly because a matcher has to be built for each burst model that a batch
  calls for: about 25 ms each at d = 5 and 220 ms at d = 9. Large batches share that cost. A small batch does not.
- Matchers are kept for the next batch, within about 1 GB (`cache_size` changes how many).
- The search covers three kinds of burst: small and long, large and short, large and long. It used to try small and
  short ones too. Without them there are half as many candidates, and at d = 5 and 7, over bursts of 0.3 to 8 qubit
  spacings, failures were the same to within noise (15,951 before and 15,943 after at d = 5; 11,761 and 11,754 at
  d = 7). The one exception found: for bursts smaller than one qubit spacing at d = 5, about 1.5% more failures
  (1,592 against 1,568, over two runs). The accuracy tables on this page were measured with all four.

How it decides: a fast linear score picks out the shots that might hold a burst. Those are then matched under the
quiet model and under the best burst model, and the burst model is used only if it explains the shot better by
enough to meet the false-alarm rate. This applies to matching. With BP+OSD, Tesseract or `WindowedDecoder` the linear
score decides.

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

## Memory across shots: `StreamDecoder`

Bursts often last far longer than a shot: about 470 rounds on Willow, tens of thousands on Sycamore. `BurstAwareDecoder`
judges each shot alone. `StreamDecoder` also remembers what the shots before it showed: that a burst is on, where it is, how
strong, and what kind of errors it causes.

```python
dec = bw.StreamDecoder(circuit)
predictions = dec.decode_batch(shots)                  # shots in the order they were taken
predictions = dec.decode_batch(shots, offline=True)    # recorded data: uses the shots after each one as well
dec.reset()                                            # before unrelated data
```

Logical failure per shot, over two decay times after an impact (470 rounds decay, 3d rounds a shot, background noise 10⁻³), at
12 random places and random times. Intervals are 95% and resample whole records. Only the reference is told the burst:

| d | burst | PyMatching, correlated | Breakwater, one shot at a time | **StreamDecoder** | **StreamDecoder, offline** | told the burst (reference) |
|---|---|---|---|---|---|---|
| 5 | relaxation, strong | 0.274% (0.258–0.29) | 0.235% (0.22–0.251) | 0.189% (0.176–0.203) | 0.187% (0.174–0.201) | 0.183% (0.169–0.197) |
| 5 | relaxation, weak and wide | 0.142% (0.13–0.154) | 0.135% (0.122–0.147) | 0.11% (0.0984–0.121) | 0.101% (0.0905–0.112) | 0.103% (0.0923–0.113) |
| 5 | phase | 0.578% (0.554–0.603) | 0.568% (0.544–0.593) | 0.39% (0.371–0.41) | 0.367% (0.349–0.386) | 0.353% (0.334–0.373) |
| 7 | relaxation, strong | 0.0261% (0.022–0.0304) | 0.0174% (0.0143–0.0209) | 0.0135% (0.0106–0.0169) | 0.0135% (0.0106–0.017) | 0.0122% (0.00944–0.0154) |
| 7 | relaxation, weak and wide | 0.0143% (0.0109–0.0176) | 0.013% (0.0102–0.0161) | 0.01% (0.00722–0.013) | 0.00907% (0.00648–0.0119) | 0.00815% (0.00574–0.0109) |
| 7 | phase | 0.0611% (0.0546–0.068) | 0.0572% (0.0507–0.0641) | 0.0309% (0.0263–0.0357) | 0.0313% (0.0269–0.0363) | 0.0274% (0.0231–0.0319) |

- **It fails less often than one shot at a time in all six cases**: 1.23 to 1.45 times less at d = 5, 1.29 to 1.85 times at d = 7.
- **Little is left to gain at d = 5.** It has 3 to 10% more failures than a decoder told the exact burst. `offline=True` cuts that
  to 4% or less. At d = 7 the counts are small, and online and offline do not differ measurably.
- **Phase bursts gain most.** One shot at a time barely improves on PyMatching there (2,146 failures against 2,183 at d = 5).
- **It takes a few shots to recognise a burst**: by the third one it has recognised 41 to 66% of bursts at d = 5 and 70 to 88% at
  d = 7.
- **Ordinary shots cost nothing measurable in accuracy**: 253 failures against 248 for PyMatching in 2 million shots at d = 5.
  Alarms came in 1.0 of 10,000 of them, as asked.
- **They do cost time**: 12 µs a shot against 6 µs for `BurstAwareDecoder` and 4 µs for PyMatching at d = 5, and 33 µs against
  19 µs and 11 µs at d = 7 (one core of a shared 2.3 GHz Xeon).
- Shots must come in order, from one device, with the burst model's assumptions: simulation only, and not tested above d = 7
  or on hardware data. It gains nothing for bursts shorter than a shot, which it leaves to `BurstAwareDecoder`.

### On a real device: `calibrate`

A device is never exactly as noisy as its circuit model says, and a steady excess of errors looks like a burst that never
ends. Show the decoder at least 20,000 ordinary shots of the device first, in order. No logical outcomes are needed:

```python
dec = bw.StreamDecoder(circuit).calibrate(ordinary_shots)
```

Here the decoder was built for the noise of the model, and the device was different (d = 5, a phase burst of strength 0.05,
failures in 85,500 burst shots). In the last column one strong burst was left among the calibration shots:

| device | false alarms, model only | calibrated | PyMatching | one shot at a time | StreamDecoder, model only | calibrated | calibrated, burst left in |
|---|---|---|---|---|---|---|---|
| as modelled | 0.012% | 0.01% | 1,060 | 1,029 | 632 | 633 | 658 |
| 1.5 times noisier | 6.6% | 0.0027% | 1,334 | 1,291 | 892 | 957 | 972 |
| 2 times noisier | 74% | 0.0053% | 1,799 | 1,788 | 1,331 | 1,474 | 1,491 |
| readout 5 times worse | 75% | 0.031% | 1,350 | 1,329 | 967 | 942 | 980 |

- **Without it, the alarm means nothing on a noisier device**: 7 to 75% of ordinary shots raise one. Decoding them suffers
  little, but the burst it reports is not there.
- **With it, at most 4 in 10,000 do**, and most of the gain stays. On devices 1.5 to 2 times noisier than the model it costs 7
  to 11% more failures under a burst, because some real bursts are recognised later.

How it decides, and why ordinary shots rarely raise an alarm, is in the docstring of `breakwater_qec.stream`. Tracking
radiation or drift through syndrome data is also studied in [arXiv:2603.18231](https://arxiv.org/abs/2603.18231),
[arXiv:2506.16834](https://arxiv.org/abs/2506.16834) and [arXiv:2511.09491](https://arxiv.org/abs/2511.09491).

## Round by round: `WindowedDecoder`

`WindowedDecoder` never looks ahead. It scores bursts as rounds arrive and decodes in overlapping windows, using
a compiled union-find decoder with a second pass for correlated errors. `push` feeds it one round at a time.

Burst strength 0.1 at the centre of the patch, 40,000 shots, no settings, one core of a 2.1 GHz Xeon:

| d | decoder | failure under the burst | µs per round, burst | µs per round, quiet |
|---|---|---|---|---|
| 3 | PyMatching, correlated | 9.37% (9.1–9.7) | 0.73 | 0.076 |
| 3 | BurstAwareMatching | 9.04% (8.8–9.3) | 1.7 | 0.13 |
| 3 | WindowedDecoder, no burst model | 9.34% (9.1–9.6) | 0.72 | 0.11 |
| 3 | WindowedDecoder | 9.17% (8.9–9.5) | 0.88 | 0.2 |
| 5 | PyMatching, correlated | 3.16% (3–3.3) | 1.5 | 0.28 |
| 5 | BurstAwareMatching | 2.39% (2.2–2.5) | 7.5 | 0.39 |
| 5 | WindowedDecoder, no burst model | 3.4% (3.2–3.6) | 3.1 | 0.56 |
| 5 | WindowedDecoder | 2.9% (2.7–3.1) | 3.9 | 0.65 |
| 7 | PyMatching, correlated | 0.542% (0.48–0.62) | 3.1 | 0.88 |
| 7 | BurstAwareMatching | 0.295% (0.25–0.35) | 26 | 0.71 |
| 7 | WindowedDecoder, no burst model | 0.615% (0.54–0.7) | 4.1 | 0.86 |
| 7 | WindowedDecoder | 0.4% (0.34–0.47) | 4.7 | 0.97 |
| 9 | PyMatching, correlated | 0.0575% (0.038–0.086) | 5.2 | 1.9 |
| 9 | BurstAwareMatching | 0.015% (0.0069–0.033) | 43 | 3.4 |
| 9 | WindowedDecoder, no burst model | 0.0475% (0.03–0.074) | 7.9 | 3.7 |
| 9 | WindowedDecoder | 0.0175% (0.0085–0.036) | 16 | 4.1 |

| d | window, commit (rounds) | live: µs to close a window, median / 99% / max |
|---|---|---|
| 3 | 6, 3 | 9 / 61 / 454 |
| 5 | 10, 5 | 22 / 128 / 374 |
| 7 | 14, 7 | 25 / 172 / 294 |
| 9 | 18, 9 | 94 / 520 / 801 |

- **It keeps part of the burst gain** while using only past rounds. It is less accurate than
  `BurstAwareMatching`, which sees the whole shot and matches exactly.
- **It is about 2 to 5 times faster** than `BurstAwareMatching` under a burst, and slower than it on ordinary shots.
  Plain correlated PyMatching, which does no burst search, is faster than both.
- **It is not real-time on a CPU during a burst.** At a 1 µs cycle a decoder must average under 1 µs per round.
  This one does so at d = 3, and at d = 5 between bursts, but not at d = 5 or above while a burst lasts. Use it to
  study round-by-round decoding, or as a reference for a hardware version.

## Reproduce

```bash
pip install "breakwater-qec[open,bposd,tesseract]"
python benchmarks/baselines/run.py --out results.json            # about an hour on 2 cores
python benchmarks/baselines/false_alarms.py --out alarms.json    # about 10 minutes
python benchmarks/baselines/speed.py --out speed.json            # a few minutes
python benchmarks/baselines/windowed.py --out windowed.json      # a few minutes
python benchmarks/baselines/stream.py --out stream.json          # about 40 minutes on 2 cores
python benchmarks/baselines/stream_noise.py --out stream_noise.json   # about 3 minutes
python benchmarks/baselines/options.py --help                    # recheck and the default search
```

The stored results are in `benchmarks/baselines/`: `surface.json`, `false_alarms.json`, `color_qldpc.json`,
`tesseract.json` (the two larger Tesseract runs), `speed.json`, `windowed.json`, `stream.json`,
`stream_noise.json` and `options/`.
