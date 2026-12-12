# Bursts for any Stim circuit, fitted to syndrome data

Two modules turn Breakwater's burst model into something usable outside PACER. `stim_burst` adds impact
bursts to any Stim circuit. `burst_fit` finds bursts in recorded detection events and measures them, so
the model's parameters can come from a device rather than from assumptions. A fit can be fed straight back
into `stim_burst`.

## Adding bursts to a circuit (`stim_burst`)

```python
import stim
from breakwater_qec.stim_burst import Burst, add_burst, failure_rates

c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=7, rounds=50,
                           after_clifford_depolarization=1e-3)
b = Burst(x=6, y=6, onset=10, length=2.5, tau=30, p_depol=0.1, p_phase=0.1)
noisy = add_burst(c, b)
print(failure_rates(c, b, shots=10_000))      # D0 (quiet decoder), F (told the burst), quiet
```

The circuit needs qubit coordinates. Every circuit Stim generates has them, as do most hand-built ones.
Rounds are read from the circuit's SHIFT_COORDS time steps (the last coordinate, as in Stim's generated
circuits), or counted every `ticks_per_round` TICKs.

The burst's strength on a qubit is exp(−distance/length) · exp(−(round − onset)/tau), cut off after
`duration` rounds. At full strength it applies three mechanisms:

- `p_depol`, depolarising errors per round: the relaxation and quasiparticle-tunnelling component, which
  protection (`protected`, `protection_factor`) reduces;
- `p_phase`, Z errors per round: impact-induced frequency shifts, which protection does not reduce.
  Kurilovich et al. (arXiv:2506.18228) measured them persisting on strongly gap-engineered qubits;
- `p_meas`, measurement flips.

Two refinements follow the measurements. `tau_phase` gives the phase component its own decay time. On
gap-engineered qubits, relaxation dips last about 10 µs while frequency shifts last about 1 ms.
`length_final` and `spread_tau` let a burst start as a hot spot and widen, as Sycamore's did: about
10 mm² at first, the whole 26-qubit patch within about 180 µs. The fast reweighting path supports both,
and tests check it against full rebuilds.

`Burst.shifted(n)` gives the same burst as seen from a shot that starts n rounds later, so a burst
spanning many shots can be simulated shot by shot. `sinter_tasks` builds sinter tasks for many bursts,
decoding each with the quiet error model (D0), with Breakwater's burst-aware decoder (E, below) and with
the burst's own model (F).

### Burst-aware decoding in sinter

`sinter_decoders` wraps the burst-aware decoder E as a `sinter.Decoder`. It can then run in
`sinter.collect` next to "pymatching", over many workers, and its results go into sinter's CSV and plots:

```python
import sinter
from breakwater_qec import sinter_decoders
from breakwater_qec.stim_burst import Burst, sinter_tasks

template = Burst(x=0, y=0, onset=0, length=2.0, tau=6, p_depol=0.06)    # or burst_presets.to_burst(...)
tasks = sinter_tasks(circuit, bursts, decoders=("D0", "E", "F"))
stats = sinter.collect(
    tasks=tasks,
    decoders=["pymatching"],                                         # D0 and F
    custom_decoders=sinter_decoders.decoders(template, [circuit]),   # E, named "breakwater-burst-aware"
    num_workers=4,
    max_shots=100_000,
)
```

E is given the burst-free circuit and the template, never the burst, so it is deployable. sinter gives a
decoder only an error model. The decoder is therefore told its burst-free circuits up front, and it
recognises each task by the burst-free model that `sinter_tasks` attaches to E tasks. Each worker builds E
once per circuit, which takes seconds at d = 3. On a d = 3, 12-round memory with one burst (4,000 shots),
the failure rates were D0 3.4%, E 2.8% and F 3.1%.

Install with `pip install "breakwater-qec[sinter]"`. Use sinter 1.16 or later: `sinter.collect` in sinter
1.15 fails on NumPy 2.4 and later, even with plain PyMatching.

## Presets from published devices (`burst_presets`)

Most people want "what does a burst like the ones measured on device X do to my circuit?", not a choice of
probabilities. `burst_presets` records what each paper measured, in physical units, with its source.
`to_burst` converts a preset to a circuit's units: rounds from the cycle time, coordinate units from
millimetres, and per-round probabilities from T1 collapse, frequency shift and readout flips.

| preset | decay time | extent | strength | rate | sources |
|---|---|---|---|---|---|
| `sycamore_2022` | 25 ms | 26 qubits | T1 15 → 1 µs | 1 per 10 s | [McEwen et al. 2022](https://arxiv.org/abs/2104.05219) |
| `willow_repetition_2024` | 369 µs (one burst; SI fits 400–700 µs) | 30 qubits | not reported | 1 per 3300 s | [Acharya et al. 2024](https://arxiv.org/abs/2408.13687) |
| `gap_engineered_phase_2025` | 1 ms | 15 qubits | 2 MHz shift | 1 per 71 s | [Kurilovich et al. 2025](https://arxiv.org/abs/2506.18228), [McEwen et al. 2024](https://arxiv.org/abs/2402.15644) |
| `mit_ll_cosmic_2025` | – | – | not reported | 1 per 592 s | [Harrington et al. 2025](https://arxiv.org/abs/2402.03208) |
| `hefei_muon_2025` | – | – | not reported | 0.40 per min per cm² | [Li et al. 2025](https://arxiv.org/abs/2402.04245) |
| `baqis_tantalum_2025` | 21 µs (bit flips; 36 µs charge parity) | ≥ 31 qubits (array-wide) | not reported | 1 per 386 s | [Li et al. 2025](https://arxiv.org/abs/2402.04245) |

```python
from breakwater_qec.burst_presets import to_burst, bursts_per_round
b = to_burst("gap_engineered_phase_2025", cycle_time_s=1e-6, mm_per_unit=0.575,   # 1.15 mm pitch, 2 units
             x=4, y=4, onset=5, idle_time_s=50e-9)                               # 2 MHz over 50 ns idle
rate = bursts_per_round("gap_engineered_phase_2025", cycle_time_s=1e-6)
```

The conversions are first order and named that way. Relaxation uses the Pauli twirl of the extra decay
per cycle, depolarising with p = gamma/2. Phase uses the twirl of an unechoed rotation,
p = sin²(π Δf t_idle), times `phase_suppression` for echoed circuits. The unechoed figure is a worst case: in the tutorial, a
2 MHz shift over 50 ns of idle time fails a distance-5 X memory 44% of the time during the burst.
Measured circuits with dynamical decoupling responded about seven times less, so set the suppression from
your own circuit. Only measured values are filled in.
Willow's 2024 bursts have a decay time, extent and rate but no reported strength or mechanism, so that
preset needs a strength (given, or fitted with `burst_fit`). `from_fit` turns a fit into a preset.
`breakwater presets` prints the table with each preset's notes.

## Fitting bursts to data (`burst_fit`)

```
breakwater fit-bursts circuit.stim detection_events.b8 --cycle-time-us 1.1 --out fit.json
```

or, from Python, `burst_fit.fit(circuit, chunks)` with any iterator of detection-event arrays in
acquisition order (`iter_b8` and `iter_01` stream Stim's shot formats from disk).

1. Quiet detection rates come from a calibration block, with its noisiest 1% of shots trimmed.
2. The search scores every window of W rounds by the largest detection excess over any detector's
   neighbourhood. Each neighbourhood is compared with its own quiet mean and variance, measured on the
   calibration block, so correlations between detectors are accounted for. A window counts only if it and
   the next `persist` − 1 windows without overlap all exceed the threshold. A burst lasts many windows; a
   chance cluster of detections fills one.
3. Each event gets a decay time (an exponential plus a constant, fitted after the peak), a centre, a
   decay length of the excess with distance, the number of detectors affected, the peak detection
   probability, and the share of the excess on detectors that see only X errors, only Z errors, or both.
   The detector types are found by injecting errors into the circuit's data qubits. Phase errors appear
   only on detectors that see Z errors, so that share separates phase bursts from relaxation bursts.
4. The summary pools events: the rate per round and per second, the distributions of each quantity, and a
   single decay time fitted to all events' curves together. Single events are noisy; the pooled fit is not.
   `to_burst` returns a `stim_burst.Burst` with the fitted shape, its strength calibrated by simulation
   so that its peak detection probability matches the data.

### Fit quality and uncertainties

Every summary reports:

- each event's R² for one exponential;
- on the curve pooled over events, one decay time against two (fast and slow). Two is preferred only when
  it lowers BIC by more than 10, each component carries at least 10% of the excess, and the fast one lasts
  at least 2 rounds;
- 95% intervals from a bootstrap over events, for the pooled decay time and the median footprint, extent
  and peak;
- an exact Poisson interval for the burst rate.

The raw estimates are biased by the circuit. Each detector pools several qubits, which widens the apparent
footprint, and strong bursts saturate detection probabilities, which flattens the decay. `calibrate` removes
the bias with the forward model. It simulates bursts with the fitted parameters at the fitted centres on the
same circuit, as many as the data had, fits them the same way, and subtracts the difference. This is done
twice, the second time at the corrected values. Its 95% interval uses the spread of those simulated fits
with a t quantile, widened for the uncertainty of the bias estimate.

Measured on a distance-5 surface code, X memory, 100 rounds per shot, 6 bursts per run (decay 25 rounds,
length 2.5 units, p_depol 0.3):

| estimate | runs | mean (truth) | 95% intervals that cover the truth |
|---|---|---|---|
| decay time, raw pooled fit with event bootstrap | 12 | 28.6 rounds (25) | 10 of 12 |
| footprint length, raw median with event bootstrap | 12 | 3.13 units (2.5) | 5 of 12 |
| decay time, calibrated | 8 | 25.0 rounds (25) | 8 of 8 |
| footprint length, calibrated | 8 | 2.79 units (2.5) | 8 of 8 |

Calibration removes the decay-time bias and halves the footprint bias, and its intervals cover the truth.
The price is width: about ±8 rounds of decay time from six events. The event bootstrap alone is too narrow
to quote.

On a burst with two components (relaxation decaying over 4 rounds, phase over 40), the pooled comparison
preferred two decay times and found a fast component of 4.9 rounds and a slow one of 28. On bursts with one
25-round decay it preferred one. With three detected events the slow component came out short, so treat a
two-timescale split from few events as qualitative.

### Choosing the threshold

The threshold sets the false-alarm rate, and real datasets are large. Google's repetition-code run has
2×10¹⁰ cycles, so a rate of one false event per 10⁸ rounds would swamp its six real bursts.
`null_threshold(circuit, rounds, false_alarms)` simulates burst-free shots from the circuit, fits the
upper tail of the search score, and extrapolates the threshold expected to give `false_alarms` false
events in `rounds`. For a distance-15 repetition code at 2×10¹⁰ rounds it gives z ≈ 10.4. The highest
score in 3×10⁵ simulated quiet rounds was 4.6, so that is a long extrapolation, and real devices have slow
correlated noise the circuit's model lacks. Events close to the threshold are therefore the likeliest
false alarms, and every report lists each event's peak score.

### Validation (synthetic data with known answers)

All on a distance-15 repetition code with 101 rounds per shot, bursts injected with `stim_burst`:

| check | result |
|---|---|
| three bursts (length 3, decay 40 rounds), four seeds | all found in every seed; pooled decay 38–48 rounds; median length 2.9–3.5 |
| centres | within 1.5 units of the truth |
| quiet data, 3×10⁵ rounds | no events |
| thresholds extrapolated for 0.1 false alarms per 3×10⁵ rounds, then tested on new quiet data | 0 false alarms in each of 4 runs |
| phase-only burst on a distance-5 surface code (X memory) | found; over 90% of the excess on Z-sensitive detectors |
| detection power (20 bursts each, decay 40) | 0% at p_depol 0.05, 27% at 0.1, 73% at 0.2, 100% at 0.3 |

Single-event decay times scatter widely (23 to 67 rounds for a true 40), which is why the pooled value is
the one to quote, after calibration (see Fit quality and uncertainties). Throughput is about 1.25 ms per shot of a distance-29, 1,000-round repetition code on
one core, so Google's 2×10⁷ shots take about 7 core-hours.

## Burst-aware decoding for any circuit (`burst_decode`)

`BurstAwareDecoder(circuit, template)` takes any circuit and a burst template, for example
`burst_fit.to_burst(...)`. Template position and onset don't matter, because the decoder searches over
them. It builds candidate bursts over the qubits' bounding box and over onsets from two decay times
before the shot to its end. Each shot's detection events are scored against every candidate by a
likelihood ratio, and the shot is decoded with the best candidate's matcher when the score clears a
threshold calibrated on simulated quiet shots. It is deployable: it never sees the burst itself.

On a distance-5 X-memory surface code (30 rounds, background noise 10⁻³), with bursts at random positions
and onsets, scored by the share of the gap between quiet matching (D0) and matching told the realised burst (F, a
reference, not an optimal bound)
it closes:

| true bursts compared with the template | D0 | E | F | gap closed |
|---|---|---|---|---|
| matched | 0.048 | 0.038 | 0.032 | 0.61 |
| twice as strong | 0.176 | 0.142 | 0.131 | 0.76 |
| twice the decay time | 0.062 | 0.046 | 0.039 | 0.68 |
| phase errors only | 0.073 | 0.057 | 0.040 | 0.48 |
| half the size | 0.0070 | 0.0067 | 0.0038 | 0.10 |

On burst-free shots E failed exactly as often as D0 (0.001).

### Speed: reweighting instead of rebuilding

`burst_reweight.BurstModel(circuit)` maps every place a burst can act to the error-model edges it feeds,
once per circuit. Tagged probe errors are explained by Stim; each symptom's graph-like decomposition comes
from the quiet model's own decomposition, or the probe's for symptoms only bursts produce. A burst then
costs a few sparse products in log space, and a matcher is built straight from the check matrix. Tests
confirm the result is the full rebuild's: detector probabilities agree to 10⁻⁶ relative, matchers agree
on 99.5% or more of shots (100% in the checks run so far), and quiet matching is PyMatching's exactly. The
decoder uses it by default (`method="reweight"`). It builds matchers only for candidates a shot selects.

| circuit | detectors | one-time model build | per burst: full rebuild | per burst: reweight |
|---|---|---|---|---|
| surface code d = 5, 30 rounds | 720 | 0.6 s | 71 ms | 2 ms |
| surface code d = 11, 50 rounds | 6,000 | 6.4 s | 1.14 s | 12 ms |
| repetition code d = 29, 1,000 rounds | 28,028 | 7.9 s | 1.52 s | 30 ms |

The d = 5 decoder with 125 candidates now builds in 1.0 s instead of 22.9 s, with identical results.
`compare` reproduces this table for any circuit. The Google driver's `--decode` option re-decodes the
recorded shots around each burst it finds with D0 and E, and scores both against the recorded logical
outcomes.

### Fusion Blossom backend (`fusion_decoding`)

PyMatching fixes a graph's weights when a matcher is built, so every reweighting above ends in a new
matcher. Fusion Blossom takes edge weights with each syndrome, so `fusion_decoding` builds one solver per
circuit and sends only the edges a burst changed with each shot. It needs `pip install -e ".[fusion]"`.

```python
import breakwater_qec as bw
from breakwater_qec.burst_decode import BurstAwareDecoder
from breakwater_qec.fusion_decoding import FusionBurstAware, FusionBurstMatching

model = bw.drop_in.burst_model(circuit)
fb = FusionBurstMatching(model)
predictions = fb.decode_batch(detection_events, burst)   # a known burst, as from a trigger

decoder = BurstAwareDecoder(circuit, template, model=model)
predictions = FusionBurstAware(decoder).decode_batch(detection_events)   # decoder E, no trigger
```

Both are exact minimum-weight matching on the same graph as the PyMatching path and give the same
predictions. Fusion Blossom is faster only when every shot needs new weights (1.5 to 2.8 times at
d = 5 to 11); when one set of weights serves many shots, PyMatching is far faster. The module is internal
(see [API_STABILITY.md](API_STABILITY.md)) and may change. Full comparison, confidence intervals and a
study of precomputed weight tables: `benchmarks/fusion_blossom/README.md`.

## Detecting bursts in real time (`StreamingBurstDetector`)

The search also runs one round at a time. `push(round_bits)` updates a running window sum per
neighbourhood and confirms a burst when the current window and the P − 1 windows ending W, 2W, ... rounds
earlier all exceed the threshold. This is the batch search's rule applied as data arrive; a test checks
that it flags the same rounds, offset by P·W − 1.

On the distance-15 repetition code (14 detectors), with bursts decaying over 40 rounds:

| quantity | result |
|---|---|
| bursts confirmed (p_depol 0.3 and 0.5, 10 each) | 20 of 20 |
| rounds from onset to confirmation | median 22–24, range 21–54 |
| work per round | 64 additions, 14 comparisons, no matching |
| Python time per round | 30 µs |

At Google's 1.1 µs cycle, confirmation 22–24 rounds after onset is about 25 µs. That is early in a burst
that decays over 369 µs. The per-round work is a few dozen integer additions, which dedicated decoder
hardware does well within a cycle. The 30 µs Python figure measures this implementation, not the method.
A flag can switch a live decoder to burst weights, or mark shots for post-selection.

## Fitting Google's 2024 data

The data behind Google's below-threshold paper are public (Zenodo 10.5281/zenodo.13273331, CC-BY-4.0). The
paper reports that the distance-29 repetition code's logical performance is limited by rare correlated
bursts: six in 2×10¹⁰ cycles, decaying with a time constant of 369 ± 6 µs over neighbourhoods of roughly
30 qubits, of unknown origin and unlike the tens-of-milliseconds impact events seen earlier (Acharya et
al., arXiv:2408.13687, Fig. 3).

```
python research/experiments/burst_fit/google_2024.py EXTRACTED_DIR --out fit_out --workers 8
```

finds every folder with a Stim circuit and a detection-event file. It sets the threshold from the circuit,
runs the search, and writes `fit.md`, a table of this fit against the published values, along with
`summary.json` and a calibrated `burst_model.json`. The archive's own README documents its layout and
shot ordering. The script saves a copy of it and stops on any mismatch between a circuit and its data,
rather than guessing. The repetition-code archive is 65 GB, so the run belongs on a machine with internet
access and disk space, not in this workspace.

Recovering the published numbers, from raw data with a general-purpose tool, would validate the fitter on
hardware. The fitter also measures what the paper doesn't report per event: footprint, peak strength, and
the split between bit-flip and phase bursts across the bit-flip and phase-flip codes. And it gives a
simulation model of those bursts that can be put into any other circuit. The full run is done: 10 bursts,
517 µs, about 35 qubits, holdout consistent. Every event ships as `burst_presets.catalogue("willow_repetition_2024")`;
see [WILLOW_2024.md](WILLOW_2024.md).

## Holdout test

`burst_holdout` checks whether a fitted burst model predicts data it was not fitted to. Whole experiments
are split into a fit half and a test half, stratified by circuit and fixed by a seed. The fit half's
prediction is written to `holdout_prediction.json` before the test half is scored. The checks are:

- the burst count, against a gamma-Poisson predictive interval that includes the fitted rate's uncertainty;
- the pooled decay time and the median footprint, by exact permutation tests between the halves;
- the share of test events inside the fit half's order-statistic decay range, against its beta-binomial
  distribution.

Checks are combined at a Bonferroni level. In simulation, with the same physics in both halves, none of
180 runs (3 to 8 events per half) was called inconsistent. With 8 events per half, a doubled decay time was
caught in 20 of 20 runs. With 3 events per half a permutation check cannot reach its level, and the report
says so. Both halves use the same estimator, so the bias that `calibrate` corrects cancels. A
"consistent" verdict means the held-out data did not contradict the model; it does not validate the
model's physics.

    python research/experiments/burst_fit/google_2024.py DATA --out results/google_fit --holdout --decode

## Real hardware background: the footprint score

A trial on one experiment of Google's 2024 distance-29 repetition-code archive (1e8 rounds) found 2,983
events with the plain search. Most touched 2 or 3 detectors for 10 to 50 rounds. The paper reports six
bursts in the whole 2e10-round archive, each over about 30 qubits and decaying in 369 us. The events
were short local excursions, such as a leaked or TLS-coupled qubit, which the simulated noise used for
the threshold does not contain. They are not bursts.

Two changes fix this:

- `FitConfig.detector_cap`: each detector's own window z is capped before the neighbourhood sums it,
  and the capped sum is standardised by its quiet mean and sd. An excursion on m detectors then adds at
  most about m times the cap, while a burst adds the cap from every detector it raises. `None` keeps the
  plain sum. On a synthetic chain with 60 two-detector blips and two broad bursts, the plain score flags
  the blips. The capped score (cap 3, radius 5 spacings) finds exactly the two bursts
  (tests/test_burst_footprint.py).
- `data_threshold`: the threshold from the real data's own score tail, extrapolated to the target false
  alarms like `null_threshold`. Bursts are about one per 3e9 rounds, so they do not shape the tail it fits.
  The fit stops below the ten largest scores. `google_2024.py` uses the larger of the data and
  simulated thresholds by default.

`google_2024.py --inject-test N` is the positive control. It adds N simulated bursts with the published
decay time to real shots, using the archive's noiseless circuit for the bursts' flips. Each burst's
decay length is the distance from its impact to its 30th-nearest qubit (`--inject-qubits`), so the
footprint matches the published one on any layout. A fixed length in spacings does not: on the
distance-29 repetition code, a chain snaking across the chip, 2 spacings reaches about 9 qubits. It then reports how many the search recovers at each strength, and how many other
events it finds. The script also stops when one experiment yields more than `--max-events-per-experiment`
events (default 100), and it writes event curves to `event_curves.npz` instead of the JSON.

### Search window and long bursts

The default 10-round window was tuned on short simulated bursts. Google's bursts decay over about 335
rounds. A burst that raises each detector only modestly per round, but for hundreds of rounds, barely
moves a 10-round score, and a longer window collects more of its excess. Trial 3 on Google's data
injected bursts of the published decay time and recovered none at p_depol up to 0.2. Those bursts reached
about 9 qubits through a 10-round window. Choose the window with the injection test: run it at several
windows (`--window`) with the published footprint, at a fixed false-alarm target, and keep the window that
recovers the most.

Trial 4 (X/sample_00, injected bursts of the published footprint and decay time, 10 per strength, 0.05
expected false alarms over the archive):

| p_depol | window 10 | window 50 | window 150 |
|---|---|---|---|
| 0.05 | 0/10 | 0/10 | 0/10 |
| 0.1 | 0/10 | 0/10 | 0/10 |
| 0.2 | 0/10 | 10/10 | 10/10 |
| 0.3 | 10/10 | 10/10 | 10/10 |

No window found anything in the real data, or any event besides the injected ones. `google_2024.py` now
defaults to a 50-round window. This was tuned on X-basis data, so it must be confirmed on Z-basis data
before the full run.

## Full fit of Google's 2024 distance-29 archive

All 200 experiments (2×10¹⁰ rounds), 50-round window, capped footprint score, threshold 6.06 (data tail,
0.05 expected false alarms), calibration on. Results are on the `results` branch under
`burst_fit/google_2024_rep_d29/full/`.

| quantity | Breakwater | Acharya et al. 2024 |
|---|---|---|
| bursts | 10 (rate 2.4–9.2 per 10¹⁰ rounds) | 6 large bursts |
| decay time | 517 µs calibrated (462–572); 540 µs pooled raw | 369 ± 6 µs for the Fig. 3d example; 400–700 µs from the supplement's fits |
| footprint | median 17 of 28 measure-qubit detectors (13–25) | roughly 30 qubits |
| holdout (5 bursts each half) | consistent on count, decay time, footprint and spread | – |

The six published bursts fall inside the rate interval. The five strongest events (peak z 10.5 to 12.2) each
light 20 to 25 detectors. The weakest, at z 6.4 against the 6.06 threshold, is the likeliest false alarm.
On a chain, 17 detectors span about 35 qubits, which matches the published footprint. Re-decoding 50
shots around the bursts gave 1 failure with plain matching and 0 with the burst-aware decoder: too few to
measure what burst awareness adds on a distance-29 code.

### Matched filter on real data (trial 6)

Z/sample_00, the same injected bursts as trial 5, matched filter at the 369 µs default decay time:

| p_depol | 50-round window | matched |
|---|---|---|
| 0.1 | 2/10 | 0/10 |
| 0.125 | 8/10 | 1/10 |
| 0.15 | 9/10 | 6/10 |
| 0.175 | 10/10 | 5/10 |
| 0.2 | 10/10 | 8/10 |

Neither found anything in the real data. The matched score's threshold was 12.5, against 5.97 for the
window. Its tail on real data is heavier: the log rate falls 3.1 per unit of z, against 5.7. A kernel that
integrates about 1,000 rounds accumulates the slow drifts in background detection rate that real hardware
has, and the synthetic chain did not. So on Google's data the window search stays the default. The matched
filter is for stationary backgrounds, and `sensitivity` checks which applies to a device. Subtracting a
slowly moving local baseline before filtering might recover its advantage. That is untested.
