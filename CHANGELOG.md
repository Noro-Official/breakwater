# Changelog

All notable changes to Breakwater are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) from its first public release; see
[docs/API_STABILITY.md](docs/API_STABILITY.md) for what counts as public API.

## [Unreleased]

### Added
- `breakwater bench byod-decode` (`breakwater_qec.byod_decoders`): run decoder plug-ins on the Mitten burst
  replay with the bundled baseline's inputs and per-record timing. Built-ins `bposd` (ldpc BP+OSD; default
  settings reproduce the bundled BP+OSD-0 counts) and `bplsd` (ldpc BP+LSD, LSD-0), with BP iterations and
  orders set from the command line, or your own decoder as `package.module:factory`. Outputs are predictions
  that `byod-score` and `byod-leaderboard --submission` read, and `timing.json`; `--checkpoint` resumes long runs.
  LSD-0 with 32 BP iterations is the default decoder, on the advice of Timo Hillmann (RWTH Aachen
  University) to use LSD-0 with few BP iterations for speed and many for accuracy.
- `breakwater hold followup`: two pre-registered follow-ups to the hold-the-merge studies, each with its own
  protocol in `hold/protocols/` (registered by merging to main, checked like `hold confirm`) and the
  `hold-followup` workflow. `--study onset` (HOLD_ONSET_DOSE_MATCHED_01) re-runs study MB's 64 dose-matched
  impacts per distance (d = 9-15) with the burst channels read at the onset round, the weaker amplitude
  convention; `--study trigger` (HOLD_TRIGGER_HELDOUT_01) scores the standard, always-hold and
  detection-count-triggered schedules on fresh 256-impact banks at d = 9 and 11 with the onset drawn at
  random for every impact, after calibrating the trigger on burst-free shots only.
- `breakwater hold confirm run` saves progress after every chunk of shots and resumes inside an impact
  (same seeds, same counts), so impacts longer than one CI job can finish; the
  `hold-confirm` workflow caches the simulator's circuits between jobs.
- Breakwater on your own Stim circuit, in the tools you already use (`breakwater_qec.drop_in`, exported at
  the top level). `bw.add_bursts(circuit, preset=..., at=..., onset=...)` layers published bursts on any
  circuit with qubit coordinates, converting the preset's seconds and millimetres with a cycle time and the
  neighbour spacing read from the circuit. `bw.burst_matching(circuit, ...)` returns an ordinary
  `pymatching.Matching` reweighted for a burst a trigger reported. `bw.BurstAwareMatching(circuit, ...)` is
  decoder E behind PyMatching's `decode`/`decode_batch` interface, for shots with no trigger.
  `bw.with_line_coords` adds coordinates to Stim's repetition codes. See docs/STIM.md,
  `examples/08_use_with_stim.py` and `examples/colab_use_with_stim.ipynb`.
- The burst catalogue of Google's 2024 distance-29 repetition-code archive (Zenodo 10.5281/zenodo.13273331),
  as found and fitted by Breakwater: 10 bursts in 2.002e10 rounds, 517 us calibrated decay, median 17 spatial
  detectors, holdout consistent. Every event, the method and the caveats are available as
  `burst_presets.catalogue("willow_repetition_2024")`, and the fit as the preset `willow_repetition_2024_fit`.
  See docs/WILLOW_2024.md.
- `breakwater_qec.sinter_decoders`: the burst-aware decoder E as a `sinter.Decoder`, for
  `sinter.collect(custom_decoders=sinter_decoders.decoders(template, [circuit]))`. `stim_burst.sinter_tasks`
  builds E tasks (`decoders=("D0", "E", "F")`), and the new extra `breakwater-qec[sinter]` installs
  sinter 1.16 or later. sinter 1.15's `collect` fails on NumPy 2.4 and later.
- `breakwater monitor` (`breakwater_qec.monitoring`): bursts in qubit-array monitoring data that has no QEC,
  such as per-qubit bit-flip or charge-parity traces with muon-detector times. Returns a burst catalogue
  (rate with a Poisson interval, pooled recovery time, raised qubits, centroid and decay length, peak
  strength, sensor coincidence against chance) and turns it into a `PhysicalBurst` preset or a Stim `Burst`.
  See docs/MONITORING.md and `examples/07`.
- Preset `baqis_tantalum_2025` (Li et al., Nat. Commun. 2025): 21 us recovery (36 us by charge parity),
  array-wide footprint of at least 31 qubits at 1 mm, 1 bit-flip burst per 386 s. The rate-only
  `hefei_muon_2025` preset from the same paper is unchanged.
- `breakwater hold assess` (`breakwater_qec.hold.own_data`): run the hold on your own detection-event data.
  Finds bursts in per-round counts or Stim detection events and fits their decay, calibrates the trigger on
  quiet stretches, replays bursts like yours on a lattice-surgery CNOT under the open burst model with both
  schedules, and returns a verdict with a burst-bootstrap interval. See docs/HOLD.md.
- `breakwater hold decoders` (`hold.compare_decoders`): run PyMatching (`D0`, or the oracle `F`), BP+OSD
  (`BPOSD`, extra `bposd`) or your own decoder plug-in on the same bursts under the standard and held
  schedules, with each decoder's held/standard ratio and what it was shown.
- `breakwater hold confirm` (`breakwater_qec.hold.confirm`): the pre-registered confirmation of the hold's
  Lambda at d = 9 to 17 on fresh dose-matched impacts (protocol `HOLD_CONFIRM_LAMBDA_01`), with a registration
  check against the public main branch, resumable sharded sampling, the `hold-confirm` workflow and a
  pass/fail verdict under the frozen rule.
- `operations.cnot(..., hold=)`: the open-model CNOT with its ZZ merge held for extra rounds.
- Faster open-model compilation: a candidate observable already in the span of the detectors and the
  kept observables is rejected without Stim's logical-error search (same circuits, 7x faster at d = 5).

### Fixed
- docs/BYOD_BENCHMARK.md: the Mitten leaderboard's only external comparator was ldpc BP+OSD-0 stopped at
  eight BP iterations, which is badly undertuned on this code, so the reported 17.12 pp lead of the
  in-house expanded adaptive decoder overstated it. The table now adds BP+OSD-0 at 1000 iterations
  (11.91% burst failures, 7.34 pp better than expanded adaptive) and BP+LSD-0 at 32 iterations, with their
  predictions in `docs/results/mitten_ldpc_tuned/`.
- `breakwater hold rerun` no longer requires the regenerated impact pool to match byte for byte, which depends
  on the machine; it checks the chosen impacts' median peak dose against the selection instead and reports the
  byte hash. `find_simulator`'s test no longer finds the CI checkout.

## [0.13.0] - hold the merge

### Added
- Burst-aware lattice-surgery scheduling (`breakwater_qec.hold`, `breakwater hold`): hold a CNOT's ZZ merge
  while a flagged burst decays, then start the XX merge. `CnotSchedule` and `HoldScheduler` build the
  standard and held schedules round by round; `DetectionCountTrigger` is a syndrome-only trigger calibrated
  to a false-trigger rate on burst-free shots; `regime` says whether a planned use lies where the hold was
  measured to help; `cost` gives its time cost. See [docs/HOLD.md](docs/HOLD.md).
- `breakwater hold reproduce` recomputes the main result of "Holding a lattice-surgery merge restores error
  suppression under radiation bursts" (Kim 2026) from the published per-impact counts, which ship with the
  package and are hash-checked: the frozen per-distance intervals and trend label exactly, and the post-hoc
  suppression factors (6.3 [5.1, 8.2] per distance step with the hold, 1.5 [1.0, 3.1] without) to the
  paper's precision. `--plot` draws its Fig. 2a.
- `breakwater hold rerun` re-simulates a published impact with the released PACER simulator and tests the
  counts against the published ones.
- Example `examples/05_hold_the_merge.py`.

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
