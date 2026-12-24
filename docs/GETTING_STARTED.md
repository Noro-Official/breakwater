# Analysis tasks

New here, or only want to decode? Start with the [quickstart](QUICKSTART.md). This page covers the wider toolbox:
layouts, reliability, planning and recorded data.

    pip install breakwater-qec            # exposure, reliability, plan
    pip install "breakwater-qec[open]"    # adds Stim and PyMatching for burst_failure and diagnose
    pip install "breakwater-qec[all]"     # also matplotlib, pandas and PyYAML
    python examples/00_quickstart.py      # or open examples/00_quickstart.ipynb

The quickstart takes about three seconds without Stim.

## Twelve tasks

You give Breakwater a device and a noise model and ask one question. Each task is a Python function and an
experiment-file task, and both run the same code.

| task | question | needs |
|---|---|---|
| `exposure` | Which burst footprints can this layout not correct, and which qubits should be hardened first? | a layout |
| `reliability` | What is the chance a computation of a given length survives? | a burst rate and P(failure per burst) per design |
| `plan` | How many shots or bursts would settle the question? | the effect to resolve |
| `burst_failure` | How often does one burst fail this circuit, decoded as if quiet and with the true burst's model? | a Stim circuit, Stim |
| `diagnose` | Where are the bursts in this recorded data, and what are they like? | the circuit and its detection events, Stim |
| `optimize` | How should this layout be rearranged, and which qubits hardened, to reduce exposure? | a layout |
| `decide` | Which design should I choose when the burst physics is uncertain, and is it worth measuring first? | candidates and noise models |
| `sensitivity` | How strong must a burst be for the search to find it in my own data? | the circuit, its noiseless form and recorded events, Stim |
| `compare_decoders` | How does my decoder do against D0, F and E on the same burst shots? | a Stim circuit, Stim |
| `stress_test` | How much do leakage, drift, crosstalk or a burst multiply the failure rate? | a Stim circuit, Stim |
| `diagnose_archive` | Where are the bursts across this whole archive of experiments? | an archive folder, Stim |
| `streaming_benchmark` | How fast and how soon does the live detector catch a burst, and how often does it cry wolf? | the circuit, its noiseless form and recorded events, Stim |

Devices: `Device.surface_code(d)`, `Device.from_layout(path or PlacedCode)`, `Device.from_stim(path or
circuit)`, and `device.with_layout(...)` to give a circuit device its layout, so one device serves every
task. In an experiment file, a device can hold one circuit key and one layout key. Noise models: `NoiseModel.preset(name)` (see `breakwater presets`), `NoiseModel.from_fit(summary)`
and `NoiseModel.custom(decay_time_s=..., footprint_mm=..., rate_per_s=...)`.

Each task returns a `Result`:

- `rows` and `summary`, the main table and the headline values;
- `notes`, the assumptions the numbers rest on, which always appear in the report;
- `report()`, readable markdown that includes the Python to reproduce the result;
- `to_frame()` (pandas), `to_csv()` and `plot()` (matplotlib);
- `spec`, the experiment file that reproduces it, and `python()`, the same as code;
- `save(folder)`, the bundle described below.

## How the tasks connect

- `burst_failure` gives the extra failure one burst causes, with its raw counts. Pass the Result itself as
  a design to `reliability` (`designs={"layout A": bf}`), and the counts carry their uncertainty into the
  survival chance. In an experiment file the same number is the string in
  `summary["net_failure_measured"]`, such as `"450/2000-12/2000"`.
- `diagnose` gives `result.noise_model()`, the fitted burst model, for `reliability`, `burst_failure`,
  `exposure` or `optimize`. Every model carries a validation status. A fitted model is marked "fitted,
  not validated" until a holdout and an injection test pass, and every report built on it says so.
- `optimize` gives `result.device()`, the optimized layout, for `exposure` and the other layout tasks.

## Reading the decoders

`burst_failure` decodes each burst shot two ways. D0 decodes as if the shot were quiet, as a decoder that
knows nothing of bursts would. F decodes with the true burst's error model. F is a reference that shows what
burst knowledge recovers with matching. It is not a bound: a correlated or better-calibrated decoder
can do better. Both decode the same shots, so their difference is paired (exact McNemar test).

## Hardware data

`diagnose` defaults to the settings that held up on Google's 2024 data. Each detector's contribution to a
neighbourhood score is capped, so one or two hot detectors (leakage, TLS) cannot pass as a burst. The
threshold is the larger of one fitted to the data's own score tail and one from simulated quiet data, set
for 0.05 expected false events in the whole file. With more than `max_events` events, the report warns that
the search is probably finding something other than bursts.

## Experiment files

    breakwater new reliability > experiment.json      # a template; fill in the REQUIRED options
    breakwater run experiment.json --out results/run1
    breakwater check results/run1 --recompute

An experiment file is JSON, or YAML when PyYAML is installed:

    {"format": "breakwater.experiment/1",
     "task": "exposure",
     "device": {"surface_code": 5},
     "noise": {"preset": "sycamore_2022"},
     "options": {"radius_mm": [2.0, 4.0], "protect": 3}}

Paths are taken relative to the file. An option the task doesn't take, a missing required option, an
unknown preset or a missing file is refused with a message saying what is wrong.

## Result bundles

`save(folder)` and `breakwater run --out` write:

| file | contents |
|---|---|
| `experiment.json` | the experiment, with input files copied to `inputs/` |
| `result.json` | task, summary and rows: what the certificate fixes |
| `results.csv` | the main table |
| `report.md` | the report, with assumptions and reproduction code |
| `reproduce.py` | the reproduction code as a script |
| `provenance.json` | versions, commit, platform, time, seed, input hashes |
| `figure.png` | when matplotlib is installed |
| `certificate.json` | hashes of every file; `breakwater check` verifies it and `--recompute` re-runs it |

Input files over 200 MB, such as detection-event records, are not copied. The experiment file refers to
them as `external:NAME` with their size and SHA-256. When the bundle is run again, `NAME` is looked for in
each folder of `BREAKWATER_DATA`, then beside the bundle and in its `data/` folder, then at the original
path. A file with the right name but a different hash is refused. So a bundle and its data can move to
another machine separately.

The public interface and the versioning rules are in [API_STABILITY.md](API_STABILITY.md).

## Usability targets

These are targets for v1.0, with where each stands today.

| target | status |
|---|---|
| install in under 3 minutes | `pip install` was broken until 25 Nov 2026 (license classifier); now builds. Not timed on a clean machine. |
| first example result in under 5 minutes | quickstart runs in about 3 s; time includes reading it |
| basic analysis in under 10 lines | yes: device, task, report is 3 lines |
| no accounts for local use | yes |
| no manual conversion for supported formats | Stim circuits, Stim b8/01 events, placed-code JSON, HAL exports |
| reproducibility metadata on every run | every saved Result has an experiment file, provenance and certificate |
| first-time task completion without help above 90% | not measured: needs the user test below |

### User test

Five QEC researchers who have not used Breakwater, each given three tasks without help:

1. find which burst sizes a distance-7 surface code cannot correct, and which qubits to harden;
2. compare the survival chance of two layouts for a one-hour computation, from failure counts you give them;
3. measure how often one burst fails a Stim circuit of their own.

Note every place someone stops or asks. Each repeated difficulty becomes an issue.

## Recent additions (0.10.0)

- `burst_failure` with several positions averages them with equal weights and keeps each position's
  uncertainty. Its `net_failure_measured` then reads `k1/n1;k2/n2;...-quiet/n`, which `reliability` takes.
- `diagnose` stops as soon as it passes `max_events`. `threshold_events` takes the data threshold from
  another acquisition on the same circuit, and `calibrate=True` returns the corrected model.
- `optimize` takes a list of radii with `radius_weights`, and stores the hardened qubits in the optimized
  layout. `exposure` and later `optimize` runs count them as hardened.
- research/experiments/burst_fit/google_2024.py writes `burst_model.json` from the calibrated fit (raw in
  `burst_model_raw.json`), and decodes with it.

## Choosing under uncertain physics: `decide`

    r = bw.decide(candidates={"A": layout_a, "B": layout_b},
                  noise_models={"small": bw.NoiseModel.custom("small", footprint_mm=5.0),
                                "large": bw.NoiseModel.custom("large", footprint_mm=8.0)},
                  weights={"small": 1, "large": 1})

Every candidate is scored under every model: by exposure (no Stim), or by the extra failure per burst
(`metric="burst_failure"`), or, with `duration`, by the chance a computation fails. The summary gives:

- the candidate with the lowest expected loss, the one with the lowest worst case, and the one with the
  smallest worst-case regret;
- the best candidate under each model, with ties listed, and whether one candidate is best under all;
- the EVPI: how much a perfect measurement of which model is right would save, on average. Zero means no
  measurement can change the decision. When it isn't zero, the report names the models that disagree and
  the physical quantities they differ in, which is what a measurement has to resolve.

The weights are prior beliefs, not fitted to data.

## Detection sensitivity on your own data: `sensitivity`

    r = bw.sensitivity(bw.Device.from_stim("noisy.stim"), events="detection_events.b8", ideal="ideal.stim",
                       cycle_time_us=1.1, decay_time_s=369e-6, strengths=[0.1, 0.125, 0.15, 0.2])

This adds bursts of a given decay time and footprint (30 qubits by default) to your recorded shots,
runs the search with the settings `diagnose` uses, and reports per strength how many were found, with a 95%
interval, and how many other events appeared. Tune search settings on one acquisition and confirm them on
another. On Google's 2024 distance-29 data, a 50-round window found about half the bursts at p_depol 0.1
and all of them at 0.175, with no false alarms.

## Circuits from layouts

`Device.surface_code(5).with_memory_circuit(rounds=10)`, or `{"surface_code": 5, "memory_circuit":
{"rounds": 10}}` in an experiment file, generates a Stim memory circuit for any placed CSS layout. Qubits sit
at their layout positions, detectors carry (x, y, round), and the observables are the code's logical
operators. The CNOT schedule defaults to `"auto"`. It tries interleaved schedules, in which each check orders its
qubits by one of 8 geometric orders and each candidate is kept only if overlapping X and Z checks still
commute, and sequential ones with random orders. It measures each candidate's circuit distance with Stim and
keeps the largest, then the shallowest. On a rotated surface code that finds the standard depth-4,
hook-safe kind of schedule. `device.circuit_info` records the schedule, its depth and its distance, and
`burst_failure` reports them. `"sequential"`, all Z checks then all X checks, is always valid but deeper.
With it, optimized layouts go through `burst_failure`, `compare_decoders`, `stress_test` and
`decide(metric="burst_failure", memory_rounds=...)`.

## Hardening that only partly protects

A hardened qubit keeps `protection_factor` of a burst's strength: PACER's default is 0.1, and 0 means never
erased (the upper bound). `optimize` stores the factor in the layout with the hardened qubits, and
`exposure` reads it. The circuit tasks apply it on circuits generated from the layout. They say when they
can't, because a circuit loaded from a file has no known qubit mapping.

## Your own decoder

    r = bw.compare_decoders(device, noise, cycle_time_us=1.0, pitch_mm=1.15,
                            decoders={"mine": my_factory, "E": "E", "file": {"import": "mypkg.dec:Decoder"}})

A decoder is a sinter-style object, a factory taking a `stim.DetectorErrorModel` and returning something
with `decode_batch`, or an import path, which experiment files need. Each decoder says whether it is shown
the quiet error model, so it is deployable, or the burst's, so it is a reference only. `burst_failure(...,
decoder=...)` measures the extra failure per burst for your decoder.

## Other noise

`extra_noise` in `burst_failure` and `compare_decoders`, and the scenarios of `stress_test`, take
noise plug-ins: `{"kind": "leakage", "rounds": 40}`, `{"kind": "drift", "slope_per_round": 0.01}`,
`{"kind": "crosstalk", "p": 1e-3}`, or any object with `apply(circuit)`. Decoders keep the error model they
were built for, so a plug-in is physics they weren't told about.

    r = bw.stress_test(device, noise, scenarios={"leakage": [{"kind": "leakage", "rounds": 40}],
                                                 "burst": {"plugins": [], "burst": True}}, max_multiplier=3)

## Restarts

With `flagged` above zero, `reliability` treats a detected burst failure as a restart, losing
`restart_overhead` each time. It reports the expected number of attempts, the wall-clock time to one
completed run, and correct results per hour. These match a direct simulation of restarts.

## A more sensitive search

`diagnose(..., score="matched", matched_taus=[335])`, `sensitivity(..., score="matched")` and
`google_2024.py --score matched` use the matched filter for exponentially decaying bursts. On Google's
2024 data it did worse than the 50-round window (8 of 10 against 1 of 10 at p_depol 0.125). Its long kernel
picks up slow drifts in the background, which raises its threshold. See BURSTS.md. It weights
the rounds after each start by exp(-k / tau). On a synthetic chain, with one decay time near the true one,
it found 5 to 7 of 10 weak bursts where the window found 2. With three decay times it did worse, because
each one raises the threshold. Give it the expected decay time, and check the gain on your own data with
`sensitivity`.

## Optimizing for logical error rate

    r = bw.optimize(bw.Device.surface_code(5), noise, objective="logical", budgets=[0, 2, 4, 6],
                    cycle_time_us=1.1, memory_rounds=5, shots=2000)

This runs in three stages:

1. Screen several hardening sets per budget by the fast geometric score: greedy at each burst radius and
   at wider and narrower ones, plus single-qubit swaps of the greedy choice.
2. Simulate the best `finalists` with `burst_failure` on the layout's own memory circuit, bursts on a grid
   of impact positions.
3. Re-measure each budget's winner on fresh shots, so the reported number isn't the luckiest draw.

The table is a frontier: qubits hardened against confirmed extra failure per burst, with intervals, each
budget marked if no other budget is as cheap and better. `r.designs()` holds each budget's design as a
device with its circuit, and `r.device()` is the best. Sets the screen ranks low are never simulated, so
`finalists` trades run time for how much the simulation can overrule the screen.

## Whole archives

    r = bw.diagnose_archive(root="google_72Q_repetition_code_d29", cycle_time_us=1.1, workers=8,
                            checkpoint="ckpt", holdout=True, calibrate=True, progress=True)

`breakwater_qec.datasets.archive(root)` finds every folder holding a `*.stim` circuit and a
`detection_events` file (b8, 01 or dets), as in Google's Zenodo releases. The noisy circuit is preferred
when a folder has several, and the noiseless one, if present, is noted for injection tests.
`diagnose_archive` sets one threshold for the whole archive, then searches the experiments in worker
processes. With `checkpoint`, it saves each finished experiment, so a rerun with the same settings skips
it. It pools the events into one fit, and can add a holdout split by basis and calibration. This is the
library form of `research/experiments/burst_fit/google_2024.py`, which found 10 bursts in that archive.

## Workers and progress

`burst_failure`, `decide`, `sensitivity`, `optimize(objective="logical")` and `diagnose_archive` take
`workers` and `progress`. The numbers don't depend on the number of workers, because each piece of work
keeps its own seed. On Windows, a script that uses workers needs the usual `if __name__ == "__main__":`
guard. Decoders given as Python objects can't be sent to workers. Give them as `{"import":
"module:attr"}` instead.

## Weighting models by evidence

    r = bw.decide(candidates=cands, noise_models=models, weights="evidence", evidence=held_out_fit,
                  cycle_time_us=1.1)

Each model is weighted by its likelihood on a held-out `diagnose` or `diagnose_archive` result, or the
folder of a saved one. The likelihood covers the event count at the model's rate, and each event's decay
time and footprint around the model's values. The report shows the table. Use data the models were not
fitted to.

## Live detection

`streaming_benchmark` feeds recorded shots, with injected bursts, to the live detector one round at a
time. It reports the time per round, the delay from each burst's onset to the first alarm, and the
false-alarm episodes away from the bursts. The times are for the Python reference detector, an upper
bound on cost. The delays belong to the algorithm.

## sinter

`result.to_sinter_csv()` writes `burst_failure`, `compare_decoders` and `stress_test` counts in sinter's
CSV format, so sinter's plotting and merging tools read them.

## Checking a change

`python scripts/ci.py` runs what CI runs, on any operating system:

- the type check, the private-content check, the API-reference check and the tests;
- with `--archive`, the results freshness checks;
- then a wheel build, an install into a fresh virtual environment, and the quickstart and an
  experiment-file round trip, run from outside the source tree.

`python scripts/api_docs.py` regenerates [API.md](API.md) from the docstrings.
