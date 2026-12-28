# Changelog

All notable changes to Breakwater are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) from its first public release; see
[docs/API_STABILITY.md](docs/API_STABILITY.md) for what counts as public API.

## [Unreleased]

### Added
- `Burst.through_round`: the share of a burst's errors that arrive evenly through each round instead of at its start.
  `add_bursts`, `sample_impacts`, `burst_matching` and every decoder that has the circuit support it. Left unset, simulated bursts
  are the same as before.
- `breakwater evaluate` has a third simulated burst, with its errors spread all through each round.
- `benchmarks/baselines/through_round.py` compares what a decoder can assume about the timing.

### Changed
- **Decoders that search for bursts no longer assume every error lands at the start of a round.** They assume half do, unless the
  template sets `through_round`. Bursts spread evenly through the round used to give no gain; now they give 8% and 16%
  fewer failures than correlated PyMatching at d = 5 and 7. For bursts at the start of the round the change is small.
  Predictions differ from 0.16's on some shots with a burst. See docs/DECODERS.md.
- Setting up a decoder takes longer (about 2 s more at d = 9). Decoding speed is unchanged.

## [0.16.0] - wrong answers fixed, claims corrected

**Upgrade if you add bursts to circuits you did not generate with Stim, or use `diagnose`.** Both could give a wrong answer
without an error. Read "Corrected" too: the published decoding gain holds only for bursts whose errors land at the start of
each round. Two things that used to pass silently now raise an error: shots that are not bit-packed given with
`bit_packed_shots=True`, and a sinter task whose circuit is not the one the decoder was given.

### Added
- `breakwater bench byod-decode`: run ldpc's BP+OSD and BP+LSD, or your own decoder, on the Mitten burst replay. BP+LSD-0 with
  32 iterations is the default, on Timo Hillmann's advice.
- **Memory across shots.** `bw.StreamDecoder(circuit)` carries evidence of a burst from one shot to the next, for bursts that
  outlast a shot. In simulation it fails 1.2 to 1.9 times less often than `BurstAwareDecoder` on such bursts, at d = 5 and 7,
  with no measurable loss on ordinary shots. `offline=True` also uses later shots, and `calibrate` learns
  a device's own background noise from its ordinary shots. See docs/DECODERS.md and `examples/11_memory_across_shots.py`.
- `research/experiments/burst_fit/extract_bursts.py` copies the shots around the ten Willow bursts into one small file.
- **`BurstAwareDecoder(circuit, recheck="tesseract")`** decodes only the shots matching is unsure of again, with a
  slower decoder. At d = 5 it removed 18% of failures under a burst and about half of those without one.
- The search with no settings tries half as many bursts, so the first batch with bursts takes less time (d = 9:
  0.97 ms per shot instead of 1.5). Accuracy is unchanged to within noise, except about 1.5% more failures for bursts
  smaller than one qubit spacing at d = 5.

### Fixed
- **A burst no longer vanishes or lands in the wrong round because of how a circuit is written.** Rounds now come from the
  measurements each detector uses, so declaring detectors late changes nothing, and detectors with a fourth
  coordinate, such as Chromobius's colour, keep the third as time. Before, both could add no burst at all and
  `evaluate` then reported no gain.
- Burst noise is no longer placed where a reset erases it. This also affected round 0 of Stim's surface-code circuits with
  `after_reset_flip_probability`, so results for bursts that start at or before round 0 change slightly.
- **`diagnose` finds a burst in the file it searches.** One burst used to raise the automatic threshold above itself.
  Files without a burst get the same threshold as before.
- The sinter decoder checks the task's circuit when it was given only one. It used to decode with the wrong model.
- `decode_batch(..., bit_packed_shots=True)` refuses shots that are not bit-packed, as PyMatching does.
- `decoder="bposd"` works on new installs again: ldpc 3.0.0 (27 December 2026) renamed its options, so it is held below 3.
- `import breakwater_qec` takes about 0.1 s instead of 0.8.
- `StreamDecoder` warns when it sees a burst in most shots without having been calibrated. On a device noisier than its
  model it can take ordinary noise for a burst that never ends; `calibrate(ordinary_shots)` cures it.

### Corrected
- **The decoding gain is for bursts whose errors land at the start of each round.** With the same errors shared through the
  round there is no gain (1.04 and 1.08 times PyMatching's failures at d = 5 and 7). README, docs/EVIDENCE.md and
  docs/DECODERS.md now say so, and `benchmarks/baselines/within_round.py` measures it.
- **The Mitten benchmark's 17-point lead over BP+OSD was against an untuned baseline.** With 1,000 BP iterations, BP+OSD-0 beats
  every in-house decoder there by at least 7.34 points. See docs/BYOD_BENCHMARK.md.
- The search of Google's 2024 data is no longer called blind. It was not told where the bursts were, but its window was
  chosen on injected bursts of the published size and decay.
- docs/WILLOW_2024.md gives the result of the registered study `WEAK_BURSTS_01`, which it still listed as open.

## [0.15.0] - no settings needed

**Upgrading changes two defaults.** The false-alarm rate is now 1 in 10,000 (it was 1 in 50), and
`burst_matching`, `BurstAwareMatching`, `failure_rates`, `burst_decode.compare` and the sinter decoder use
correlated matching, so their numbers differ from 0.14. PACER's research modules moved to `breakwater-pacer`,
which is not on PyPI and installs from the repository. See "Changed" below for how to keep the old behaviour.

### Added
- Stim's generated repetition codes work without adding coordinates first.
- `Burst(checks_only=True)`: a burst that makes check measurements unreliable and leaves the final data readout alone.
- `ImpactBatch.save` writes labelled shots to one .npz file for another decoder. See docs/CHAINS.md and
  `examples/10_bursts_on_a_chain.py`.
- **A burst-decoding leaderboard** (`leaderboard/`): fixed shots, sealed answers, and entries made of predictions only.
- `scripts/reproduce.py` checks the README's headline numbers with one command. CI runs it on every release.
- `benchmarks/google_2022.py`, burst-aware decoding on Google's public 2022 surface-code shots. Not run yet.
- A shorter README, with separate pages for decoder builders, experimentalists and lattice-surgery researchers.
- A warning when the compiled core is missing. Before, decoding quietly became slower and less accurate.
- **Merge again.** `operations.cnot(..., gap=, merge_again=)` measures a lost ZZ parity a second time, right up to the
  start of the XX merge. The compiled circuit links the two merges, so a decoder uses both.
- **A controller for bursts during a gate.** `hold.Controller` pauses on a hint, confirms, and only then delays XX. In
  simulation it keeps about 70% of the fixed hold's benefit at d = 9, against 20 to 39% for the detection-count
  trigger, both at 1% false delays. See docs/HOLD.md and docs/results/hold_policy.md.
- `breakwater hold recover` and `breakwater hold control`, `hold.erasure_test`, and `Burst.tau_phase` for phase errors
  that outlast the relaxation.
- **No settings needed.** `bw.BurstAwareDecoder(circuit)` and `WindowedDecoder(circuit)` search small and large, short
  and long bursts at once. `decoder="auto"` uses matching where the code allows it, otherwise Tesseract or BP+OSD.
- `breakwater evaluate circuit.stim` and `bw.evaluate(circuit)`: would burst-aware decoding help this circuit?
- `bw.sinter_decoders.decoders()` with no arguments works on any task, and from sinter's command line.
- Circuits and error models can be given as `.stim` and `.dem` paths, or as Deltakit circuits.
- Short preset names (`"willow"`, `"sycamore"`), `bw.presets()`, `bw.Burst`, readable `repr`s, and errors that say
  what to do for a missing noise model, a wrong array shape or a misspelt preset.
- docs/QUICKSTART.md, and a measurement of what false alarms cost (docs/DECODERS.md#false-alarms).
- `breakwater trial` (`trial.run`): a paired test of burst-aware decoding against PyMatching on recorded shots
  with known logical outcomes. The report holds counts and settings, never raw data. See docs/TRIAL.md.
- `BurstAwareDecoder` and `burst_decoder`: burst-aware decoding with matching, BP+OSD (`decoder="bposd"`), Tesseract
  (`decoder="tesseract"`), a sinter-style decoder or your own factory. Color and qLDPC codes now work.
- Detector error models as input to `add_bursts`, `burst_matching`, `burst_decoder` and the burst-aware
  decoders, when no circuit is available. Approximate: see docs/DECODERS.md.
- `breakwater_qec.windowed.WindowedDecoder`: a compiled decoder that works round by round and finds the burst as
  it happens. Wheels are now built per platform (stable ABI, Python 3.11+). Without a C compiler, a source
  install works except for this module.
- Decoder plug-ins `C0`, `CF` and `CE` (correlated matching: blind, told, burst-aware), `bposd` and `tesseract`.
- docs/DECODERS.md and `benchmarks/baselines/`: comparisons with correlated PyMatching, BP+OSD and Tesseract.

### Changed
- Open-model circuits get their noise about 14 times faster. The circuits are identical.
- **The false-alarm rate is 1 in 10,000 by default, not 1 in 50** (`quiet_switch_rate` in `BurstAwareDecoder`,
  `BurstAwareMatching`, `WindowedDecoder`, `trial` and the sinter decoder). At 1 in 50, the 0.14 way of
  finding bursts failed 1.5 times as often as PyMatching on burst-free d = 5 shots (758 against 491 in 4 million), so
  it paid off only if over about 1.8% of shots held a burst. Pass `quiet_switch_rate=0.02` for the old behaviour. The benchmark decoder `E` is unchanged.
- **Burst-aware matching finds more bursts at the same false-alarm rate.** It now compares how well a quiet and a burst
  model explain each suspicious shot, instead of relying on a linear score. Under a strong burst with no settings,
  failures fell from 1.60% to 1.50% at d = 5, 0.211% to 0.173% at d = 7 and 0.0167% to 0.0129% at d = 9.
  `confirm=False` turns this off. The benchmark decoder `E` is unchanged, and BP+OSD and Tesseract do not use it.
- **Ordinary shots decode about 3 to 4 times faster** with burst-aware matching: 1.2 to 1.7 times PyMatching's time.
  Batches full of bursts take about as long as before, because building matchers dominates. See
  docs/DECODERS.md#speed.
- Decoders keep reweighted matchers within a memory limit (about 1 GB) instead of a fixed count of 256.
- `breakwater trial` searches a range of bursts when none is named; `--fit` fits one, as before.
- PACER's research modules moved to a separate package, `breakwater-pacer` (`packages/breakwater-pacer`):
  `archive`, `campaigns`, `chain_campaign`, `coupling`, `golden`, `headroom`, `ingest`, `m3_analysis`,
  `m4_analysis`, `model_comparison`, `protocol_analysis`, `protocols`, `regenerate`, `report`, `rerun` and
  `robustness`. `breakwater research ...` works as before once it is installed, and says how to install it
  otherwise. `breakwater_qec.campaigns` becomes `breakwater_pacer.campaigns`, and so on. No public name in
  docs/API_STABILITY.md changes, and every archived PACER quantity recomputes exactly.
- **Correlated matching is the default** in `burst_matching`, `BurstAwareMatching`, `failure_rates`,
  `burst_decode.compare` and the sinter decoder, because burst-blind correlated PyMatching matches or beats
  burst-aware plain matching. `correlated=False` restores the old numbers. Compare the sinter decoder with
  sinter's `"pymatching-correlated"`. Needs PyMatching 2.3 or later. Benchmark decoders `D0`, `E` and `F` are
  unchanged.

## [0.14.0] - silent failures fixed

**Upgrade if you decoded anything other than a surface or repetition code.** Up to 0.13.0, Breakwater's
matching decoders accepted color codes and silently ignored the errors matching cannot represent. With no
burst at all, a distance-7 color code failed 8.9% of the time.

### Added
- `breakwater_qec.theory`: the information limits behind hold the merge (PACER V14 Secs. IV-V, PACER
  Recovery Theory). Exact single-track and parity risks (Theorem 1, V14 Eq. 5), recovery profiles
  including V14's T6 channel, `required_hold` (exact, finite-bound bracket, Theorem 2 laws), the empirical
  seam-fault dead time, an exact strip decoder with hidden seam faults, the seam-blind decoder, posterior
  stopping (Theorem 7), track checks on a circuit's own detectors, V14's floor confidence construction,
  minimum-rank summaries, Theorem 5 certificates and Theorem 6 protection bounds. See docs/THEORY.md.
- `breakwater hold sweep` (`hold.sweep`): standard, held and split-and-wait CNOTs at several hold lengths
  on the open model, with V14's T6 report channel on the new seam tracks, correlated matching, and the
  theory's floor and required hold printed alongside. `--out` writes JSON with a `provenance` block (the
  full command, seeds, package versions, commit and platform). `breakwater hold need` prints the required
  hold.
- docs/results/hold_sweep_d9.md: the d = 9 hold-length sweep on the open-model CNOT (not V14's simulator).
- `breakwater_qec.impacts.sample_impacts`: a different impact (position, onset, strength, Poisson arrival)
  for every shot, in one `FlipSimulator` pass.
- Correlated matching: `burst_matching(..., correlated=True)`, `BurstAwareMatching(..., correlated=True)`,
  `BurstModel.matching(burst, correlated=True)` and the sinter decoder's options.
  `BurstModel.detector_error_model(burst)` exports the reweighted model; `burst_reweight.graphlike` drops
  the errors matching cannot use and reports their mass.
- `Burst(relax_model="twirled_amplitude_damping")`: relaxation as the Pauli twirl of amplitude damping
  (biased towards X and Y) instead of symmetric depolarising. It is supported by `add_burst`, the
  reweighting model and the impact sampler.
- `breakwater_qec.parallel.pool`: worker pools that use one math-library thread per worker.
- A `slow` pytest marker (`pytest -m "not slow"` for a quick run).

### Changed
- Every matcher Breakwater builds raises `UnmatchableModelError` when the circuit's error model contains
  errors matching cannot use, and reports how much probability would have been dropped.
  `on_unmatchable="warn"` or `"ignore"` on `burst_matching`, `BurstAwareMatching` and `BurstModel` keeps the
  old behaviour. `sinter_tasks` warns, because the decoder is chosen later.
- `add_burst` no longer refuses a burst with `p_meas > 0` on circuits with Pauli-product measurements (MPP,
  MXX, MYY, MZZ); it flips their results, one instruction per product, and the measurement record is
  unchanged. Code that relied on the `ValueError` now gets a noisy circuit instead. The reweighting model
  (`burst_matching`, `BurstAwareMatching`) and `impacts.sample_impacts` still refuse them.
- Parallel runners (`datasets.pmap`, campaign blocks, `rerun` shards) start their workers with one
  math-library thread each.
- docs/DESIGN.md records the engine decisions in the repository instead of linking to a private document.
- docs/API_STABILITY.md: the Stim and PyMatching drop-ins have been public since 0.13, not 0.14.

### Fixed
- The `sinter` and `bposd` extras can be installed together (`bposd` no longer pins `sinter<1.16`).
- docs/results/hold_sweep_d9.md and docs/THEORY.md: rerun on the corrected open-model CNOT. The earlier
  conclusion that longer holds cost background exposure was caused by the detector bug below and is
  withdrawn.
- docs/BENCHMARK.md: reference scores rerun on the corrected CNOT (means unchanged at 0.16 and 0.10; decoder E
  closes 40% of the gap on the central CNOT, not 57%). docs/results/open_model_vs_pacer.md is marked as
  predating the fix.
- `open_model.compile_operation` no longer keeps a check compared only with its qubits' preparation unless
  every qubit was prepared that round. Seam checks that are new at a merge had been kept as detectors that
  reached back to the patch's |+> preparation, so single faults in between fired three detectors and
  matching decoded them wrongly. The open-model CNOT failed about 2% of the time per basis at p = 1e-3 with
  no burst, at d = 5, 7 and 9 alike, and held CNOTs about three times as often. Results that sample the
  open model with a matching decoder (`hold assess` replays, `hold decoders`, `hold sweep`,
  docs/results/hold_sweep_d9.md) carried that floor; results from the PACER simulator did not.

## [0.13.0] - hold the merge

### Added
- Burst-aware lattice-surgery scheduling (`breakwater_qec.hold`, `breakwater hold`): hold a CNOT's ZZ merge
  while a flagged burst decays, then start the XX merge. `CnotSchedule` and `HoldScheduler` build the
  standard and held schedules round by round; `DetectionCountTrigger` is a syndrome-only trigger calibrated
  to a false-trigger rate on burst-free shots; `regime` says whether a planned use lies where the hold was
  measured to help; `cost` gives its time cost. `operations.cnot(..., hold=)` is the open-model CNOT with its
  ZZ merge held for extra rounds. See [docs/HOLD.md](docs/HOLD.md) and `examples/05_hold_the_merge.py`.
- `breakwater hold reproduce` recomputes the main result of "Holding a lattice-surgery merge restores error
  suppression under radiation bursts" (Kim 2026) from the published per-impact counts, which ship with the
  package and are hash-checked: the frozen per-distance intervals and trend label exactly, and the post-hoc
  suppression factors (6.3 [5.1, 8.2] per distance step with the hold, 1.5 [1.0, 3.1] without) to the
  paper's precision. `--plot` draws its Fig. 2a.
- `breakwater hold rerun` re-simulates a published impact with the released PACER simulator and tests the
  counts against the published ones. It checks the chosen impacts' median peak dose against the selection
  and reports the regenerated pool's byte hash, which depends on the machine, rather than requiring it to match.
- `breakwater hold assess` (`breakwater_qec.hold.own_data`): run the hold on your own detection-event data.
  Finds bursts in per-round counts or Stim detection events and fits their decay, calibrates the trigger on
  quiet stretches, replays bursts like yours on a lattice-surgery CNOT under the open burst model with both
  schedules, and returns a verdict with a burst-bootstrap interval.
- `breakwater hold decoders` (`hold.compare_decoders`): run PyMatching (`D0`, or the oracle `F`), BP+OSD
  (`BPOSD`, extra `bposd`) or your own decoder plug-in on the same bursts under the standard and held
  schedules, with each decoder's held/standard ratio and what it was shown.
- `breakwater hold confirm` (`breakwater_qec.hold.confirm`): the pre-registered confirmation of the hold's
  Lambda at d = 9 to 17 on fresh dose-matched impacts (protocol `HOLD_CONFIRM_LAMBDA_01`), with a registration
  check against the public main branch, resumable sharded sampling, the `hold-confirm` workflow and a
  pass/fail verdict under the frozen rule. `breakwater hold confirm run` saves progress after every chunk of
  shots and resumes inside an impact (same seeds, same counts), so impacts longer than one CI job can finish.
- `breakwater hold followup`: two pre-registered follow-ups to the hold-the-merge studies, each with its own
  protocol in `hold/protocols/` (registered by merging to main, checked like `hold confirm`) and the
  `hold-followup` workflow. `--study onset` (HOLD_ONSET_DOSE_MATCHED_01) re-runs study MB's 64 dose-matched
  impacts per distance (d = 9-15) with the burst channels read at the onset round, the weaker amplitude
  convention; `--study trigger` (HOLD_TRIGGER_HELDOUT_01) scores the standard, always-hold and
  detection-count-triggered schedules on fresh 256-impact banks at d = 9 and 11 with the onset drawn at
  random for every impact, after calibrating the trigger on burst-free shots only.
- Breakwater on your own Stim circuit, in the tools you already use (`breakwater_qec.drop_in`, exported at
  the top level). `bw.add_bursts(circuit, preset=..., at=..., onset=...)` layers published bursts on any
  circuit with qubit coordinates, converting the preset's seconds and millimetres with a cycle time and the
  neighbour spacing read from the circuit. `bw.burst_matching(circuit, ...)` returns an ordinary
  `pymatching.Matching` reweighted for a burst a trigger reported. `bw.BurstAwareMatching(circuit, ...)` is
  decoder E behind PyMatching's `decode`/`decode_batch` interface, for shots with no trigger.
  `bw.with_line_coords` adds coordinates to Stim's repetition codes. See docs/STIM.md,
  `examples/08_use_with_stim.py` and `examples/colab_use_with_stim.ipynb`.
- `breakwater_qec.sinter_decoders`: the burst-aware decoder E as a `sinter.Decoder`, for
  `sinter.collect(custom_decoders=sinter_decoders.decoders(template, [circuit]))`. `stim_burst.sinter_tasks`
  builds E tasks (`decoders=("D0", "E", "F")`), and the new extra `breakwater-qec[sinter]` installs
  sinter 1.16 or later. sinter 1.15's `collect` fails on NumPy 2.4 and later.
- The burst catalogue of Google's 2024 distance-29 repetition-code archive (Zenodo 10.5281/zenodo.13273331),
  as found and fitted by Breakwater: 10 bursts in 2.002e10 rounds, 517 us calibrated decay, median 17 spatial
  detectors, holdout consistent. Every event, the method and the caveats are available as
  `burst_presets.catalogue("willow_repetition_2024")`, and the fit as the preset `willow_repetition_2024_fit`.
  See docs/WILLOW_2024.md.
- `breakwater monitor` (`breakwater_qec.monitoring`): bursts in qubit-array monitoring data that has no QEC,
  such as per-qubit bit-flip or charge-parity traces with muon-detector times. Returns a burst catalogue
  (rate with a Poisson interval, pooled recovery time, raised qubits, centroid and decay length, peak
  strength, sensor coincidence against chance) and turns it into a `PhysicalBurst` preset or a Stim `Burst`.
  See docs/MONITORING.md and `examples/07`.
- Joint reliability search (`bw.optimize_joint`, `breakwater_qec.joint`): compare whole protection,
  scheduling, sensing and decoding policies under a common failure target and runtime budget, with a PACER
  count replay and exact policy ablations. The layout-only `bw.optimize` is unchanged. See docs/JOINT.md and
  `examples/09_joint.py`.
- Preset `baqis_tantalum_2025` (Li et al., Nat. Commun. 2025): 21 us recovery (36 us by charge parity),
  array-wide footprint of at least 31 qubits at 1 mm, 1 bit-flip burst per 386 s. The rate-only
  `hefei_muon_2025` preset from the same paper is unchanged.

### Changed
- Faster open-model compilation: a candidate observable already in the span of the detectors and the
  kept observables is rejected without Stim's logical-error search (same circuits, 7x faster at d = 5).
- The citation metadata (`CITATION.cff`, `.zenodo.json`, package author) uses the author name Jaebum Kim.

## [0.12.0] - first public release

### Added
- Burst injection for any Stim circuit with qubit coordinates (`breakwater_qec.stim_burst`): relaxation,
  phase and measurement bursts that decay in space and time, with presets taken from published devices.
- Burst finding and fitting in recorded detection events (`burst_fit`, `burst_window`), with numpy, numba
  and torch window-score backends.
- Burst-aware decoding: PyMatching models reweighted per candidate burst (`burst_reweight`, `burst_decode`).
- Static exposure maps and hardening order for placed layouts, including the HAL-RISE adapter for layouts
  from MIT EQuS's open-source HAL (`breakwater hal-rise`).
- Reliability and power planning (`bw.reliability`, `breakwater power`).
- An open benchmark with reference layouts and decoders (`breakwater bench`), and the Mitten burst replay v1
  bring-your-own-decoder benchmark for qLDPC decoders ([docs/BYOD_BENCHMARK.md](docs/BYOD_BENCHMARK.md)).
- Experiment files, provenance records and checkable result certificates (`breakwater run`, `certify`,
  `check`).
- Reproduction of PACER's archived analyses from per-event data (`breakwater verify`).
- Documentation site, Colab quickstart and worked examples.

### Changed
- PACER research commands are grouped under `breakwater research` (the old names still work), and the
  research folders `experiments/` and `regeneration/` moved to `research/`.
- Code formatted and linted with ruff; the package ships a `py.typed` marker.
