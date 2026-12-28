# API stability

## What is public

These are public. Breakwater keeps them working within a minor version and deprecates them before
removal:

- the names exported by `breakwater_qec`: `Device`, `NoiseModel`, `Result`, `SpecError`, the task
  functions `exposure`, `reliability`, `plan`, `burst_failure`, `diagnose`, `optimize`, `decide`,
  `sensitivity`, `compare_decoders`, `stress_test`, `diagnose_archive` and `streaming_benchmark`, the plug-in
  interfaces in `breakwater_qec.decoders` and `breakwater_qec.noise_plugins`, and `breakwater_qec.datasets`
  (`archive`, `read_events`, `count_shots`, `pmap`); [API.md](API.md) documents each, and `run` and
  `template`;
- the Stim and PyMatching drop-ins (from 0.13): `add_bursts`, `burst_matching`, `BurstAwareMatching`,
  `preset_burst` and `with_line_coords`, and from 0.14 `UnmatchableModelError`, exported by `breakwater_qec` from `breakwater_qec.drop_in`;
- `burst_decoder`, `BurstAwareDecoder`, `evaluate`, `Burst`, `presets` and `sinter_decoders.decoders` (from 0.15), `StreamDecoder` (from 0.16), and `breakwater_qec.engines`: the `decoder=` names,
  `build` and `configured`;
- `breakwater_qec.hold` (from 0.13): `CnotSchedule`, `HoldScheduler`, `DetectionCountTrigger`,
  `BurstConditions`, `regime`, `cost`, `triggered_failures`, `flagship` and `rerun`, and from 0.15
  `Controller`, `Plan` and `erasure_test`;
- each task function's keyword options and the meaning of the columns in its `rows` and `summary`;
- the experiment file format `breakwater.experiment/1` and the result bundle layout
  (docs/GETTING_STARTED.md);
- the CLI commands `evaluate`, `trial`, `run`, `new`, `check`, `reliability`, `power`, `presets`, `fit-bursts` and `hold`
  (`plan`, `reproduce`, `rerun`, `assess`, `decoders`, `confirm`, `recover`, `control`), and their options.

Everything else is internal: the modules under `breakwater_qec` (`burst_fit`, `stim_burst`, `hal_rise`,
`burst_reliability`, `power` and the rest) and any name starting with an underscore. Internal code is
usable and documented, but it may change in any release. Code that needs to keep working should go
through the task API.

## Versions

Breakwater uses semantic versioning: MAJOR.MINOR.PATCH.

- Before 1.0, a minor release (0.10 → 0.11) may change public behaviour. Each change is listed in the
  release notes under "Changed", with what to do instead.
- From 1.0, public behaviour changes only in a major release. A minor release adds without breaking, and a
  patch release only fixes bugs.
- A change in a task's numbers for the same inputs and seed is a change in behaviour, even when it fixes a
  statistical error. It goes in the release notes, and the old result bundles say which version made them
  (provenance.json).

## Deprecation

A public name, option or column due for removal first emits a `DeprecationWarning` that names its
replacement, for at least one minor release before 1.0 and one major release after. Experiment files keep
their format string. A new format gets a new string (`breakwater.experiment/2`), and `run` keeps reading
the old one for at least one major release.

## Result bundles

`breakwater check DIR` verifies a bundle with any later version. `--recompute` re-runs it with the
installed version and reports any difference. Point estimates must match exactly. Bootstrap or Monte Carlo
interval bounds may shift slightly when numpy's random streams change between numpy versions; the check
allows up to 5% of the interval width and says when it has done so.
