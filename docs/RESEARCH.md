# Breakwater: research status and PACER results

This page was the project README up to v0.12. It records how Breakwater reproduces and extends the PACER
results, what survived and what did not. New users should start with the [README](../README.md).

Breakwater helps decide how to protect a superconducting fault-tolerant processor against particle-impact
bursts. For a lattice-surgery operation on a chip with partial gap-engineered protection, it compares three
responses: where to place protection, what to sense, and what to tell the decoder. It reports whether the
answer holds across burst physics that has not been measured, and if not, which measurement would settle it.

Breakwater is the software arm of the [PACER](https://arxiv.org/abs/2611.14583) research program.

## Start here

```python
import breakwater_qec as bw

result = bw.exposure(bw.Device.surface_code(5), radius_mm=[2.0, 4.0, 6.0], protect=3)
print(result.report())        # table, assumptions, and the code to reproduce it
result.save("run1")           # experiment file, CSV, report, provenance, certificate
```

Ten tasks cover the common questions: `exposure`, `reliability`, `plan`, `burst_failure`, `diagnose`,
`optimize`, `decide` (choosing under uncertain physics), `sensitivity` (detection limits on your data),
`compare_decoders` (your decoder on the same burst shots), `stress_test` (leakage, drift, crosstalk and
bursts), `diagnose_archive` (a whole dataset, in parallel) and `streaming_benchmark` (live detection).
Layouts generate their own Stim circuits, and decoders and extra noise plug in. The API reference is
[docs/API.md](API.md), and `python scripts/ci.py` runs the CI checks on any machine. Each also runs from an experiment file with `breakwater run experiment.json --out DIR`. See
[docs/GETTING_STARTED.md](GETTING_STARTED.md) and `examples/00_quickstart.ipynb`.

| Name | Role |
| --- | --- |
| PACER | The research program and the placement paper |
| Breakwater | This software |
| FABLE | The decision method inside it: headroom, identifiability, information value |

## Status: v0.12.0, milestones M0 to M4 complete; task-level API; burst tools for any circuit; open model and benchmark

This release reproduces PACER's archived results before anything new is built on top. It provides:

- **Event banks** as the statistical unit, with file hashes.
- **Event-paired task tables** that keep raw shot counts and refuse unpaired comparisons.
- **Information-typed decoders.** Every result carries what its decoder knew; oracle results (`F`, `FC`,
  which are given the realised event) can never be labelled deployable.
- **Excess-risk contrasts** with the stratified, event-paired bootstrap of the PACER publication package.
- **Matched-risk protection counts**: how many protected ancillas one layout needs to match another's risk.
- **Paired effects and interactions**, such as the layout x decoder-information interaction. An effect
  that involves an oracle decoder is an observed improvement for those decoders, never a deployable gain
  and never a bound on what the information is worth.
- **Stored-data golden checks** that recompute 184 archived quantities from per-event data:

| Check | Paper item | Quantities | Data |
| --- | --- | --- | --- |
| `precision_d9` | Fig. 2a, abstract | 8 | public reproducibility package |
| `precision_d13` | Fig. 5a | 8 | public reproducibility package |
| `regime` | Fig. 5b,c (duration caps, report scale, footprint) | 144 | public reproducibility package |
| `count_sweep` | Table I, Fig. 2b (49 ancillas saved) | 8 | public reproducibility package |
| `population_d13` | d = 13 informed-decoding study (14 Nov 2026) | 16 | research branch only, not yet public |

Intervals describe Monte Carlo uncertainty under one frozen burst model. They are not robustness across
physical models; that is a separate output, still to come.

## Quick start

A longer walkthrough for new users is in [docs/GETTING_STARTED.md](GETTING_STARTED.md); file formats are
in [docs/FORMATS.md](FORMATS.md) and licences in [docs/LICENSES.md](LICENSES.md).

```bash
git clone https://github.com/Noro-Official/lattice-surgery-burst-protection   # the archived data
pip install -e ".[test]" -e packages/breakwater-pacer
export BREAKWATER_PACER_ARCHIVE=$PWD/lattice-surgery-burst-protection
# optional: the d = 13 population study export (decoder_population_v1 on the research branch)
# export BREAKWATER_POPULATION_EXPORT=/path/to/decoder_population_v1
breakwater research verify
pytest
```

Expected output of `breakwater research verify`:

```
  PASS  precision_d9       8 quantities recomputed, 0 differences
  PASS  precision_d13      8 quantities recomputed, 0 differences
  PASS  regime           144 quantities recomputed, 0 differences
  PASS  count_sweep        8 quantities recomputed, 0 differences
  PASS  population_d13    16 quantities recomputed, 0 differences
```

Without the population export, the last line is omitted and its test is skipped.

## Robustness map

`breakwater research robustness` asks whether typed protection's advantage holds across every model PACER has
varied: code distance, report-error strength, burst-duration cap, impact footprint and protection
budget. For each comparison it reports, separately:

- the contrast under each frozen model, with a nominal interval and a **simultaneous** interval that
  holds jointly across every contrast in the map (studentized max-|t| over aligned bootstrap replicates);
- whether the sign holds across all admissible values (only then is it called robust), and the frontier
  where a resolved sign flips;
- consistency with observations, which is `not assessed` until experimental constraints exist.

Replicates include **within-event resampling** by default: each resampled event's failures are redrawn
from its finite shots, which the archived intervals left out. This is correct for layout contrasts
because layouts are not coupled at the shot level ([docs/results/coupling_d13.md](results/coupling_d13.md)):
across 2.46 million shots, deep and typed fail together as often as independent samples would (ratio
1.005), despite sharing trajectory seeds. Decoders reading the same shots are coupled (phi about 0.2).

Maps: [public data](results/robustness_map.md) (CI checks it is current) and
[with the d = 13 population study](results/robustness_map_with_population.md).

What survives every layer of uncertainty:

- Typed beats deep (1.62) and shallow (3.58) at d = 9 under deployable correlated decoding, jointly across
  the whole map. This is the paper's headline result.
- Typed beats priority placement at every footprint under deployable decoding.

What does not:

- **The five-round reversal (Fig. 5c) did not replicate.** Archived: shallow/typed 0.60 (0.28-0.97),
  resolved only when shot noise inside each event is ignored (0.15-1.47 with it). A frozen confirmatory
  study ([protocol](../packages/breakwater-pacer/src/breakwater_pacer/protocols/dur5_confirmatory.json), committed before any new data existed) ran 4,800
  fresh events from an independent pool at 4,096 shots: shallow/typed **1.06 (0.85-1.30)** under D0, and
  1.05 (0.77-1.43) under the oracle F. By the frozen rule the primary comparison is unresolved; the
  interval excludes 0.60, so at a five-round cap the two layouts are indistinguishable within about 30%,
  and the archived reversal is best read as a chance fluctuation of a 600-event sample.
  [Result](results/dur5_confirmatory_result.md); raw shards, events and run metadata are on the
  `results` branch (run 45164766418, commit f2202a0).
- At d = 13 typed is lower than shallow and deep under background decoding only at the nominal level.
- With report errors off, and at twice the nominal footprint, typed's advantage is not resolved.

`universal` protects every ancilla; it is a reference ceiling, not a budget-matched alternative.

Layout x decoder information (bottom of the map): in every precision cohort, at d = 9 and d = 13, giving
the decoder the realised event **narrows the gap** between a placement and typed, resolved even with
intervals that err wide. At d = 13 the oracle all but erases the deep-vs-typed gap. Protection placement and
event information act as substitutes. These are oracle decoders: the result measures what matching told
the realised event gains, not what a deployable sensor would, and it is not a bound on what any decoder
could gain.

## Headroom check

`breakwater research headroom` computes, for a model with a finite set of event hypotheses, the exact Bayes risk
under each information set (syndrome only, partial event information, full event, a witness) and the
perfect-information headroom between them. It then says whether a planned paired campaign of N records can
resolve anything: **block** if even an ideal decoder capturing all the headroom could not, **warn** if the
realistic power is low, **go** otherwise, and **unknown** (never block) when no model is available.

On the d = 3 witness study it reproduces the stored per-record risks to 1e-14 and retrodicts the outcome:
headroom 0.098 pp, so at 8,192 records and the observed decoder disagreement rate the check warns of about
35% power at best. The study saw no resolved gain.

## Static exposure maps

`breakwater exposure` describes a lattice-surgery operation without simulating it. An operation is annotated
the way PACER's simulator builds the CNOT: sites with coordinates, roles and regions; named stabilizer tables;
the table used in each round; and the merges with the check type each one measures (`operations.Operation`,
serialisable to JSON). From that alone it computes, for every protectable ancilla and every merge, the typed
depth from the seam, the rounds measured during the merge, the temporal boundaries crossed, and whether the
check's support changes there. The typed band of the paper falls out as the measured-type ancillas within
depth w.

The CNOT annotation matches PACER's own `cnot_layout` at simulator commit e50dc7a: identical stabilizer
tables, roles, merge-only sites and typed depths at d = 3, 5, 9 and 13, frozen as a fixture in
`research/regeneration/fixtures/cnot_layout/`. The second operation is a multi-patch Z-parity measurement built with
the same geometry conventions; with two patches it reduces exactly to the CNOT's ZZ merge.

The maps in [docs/results/exposure_maps.md](results/exposure_maps.md) make three static claims. No
measured-type check changes support at a merge boundary, so measured-type boundary exposure enters only
through the seam. A Z-parity measurement puts its whole band on Z checks, which predicts a typed advantage
over the shallow layout at least as large as in the CNOT. Interior patches of a three- or four-patch parity
are reached from two seams (at d = 9 the middle patch has all 40 of its Z checks in the w = 5 band), so the
band width tuned on the CNOT may not transfer. The last two are predictions for simulation to test.

## HAL-RISE (subproject)

HAL-RISE measures how exposed hardware-aware code layouts are to correlated bursts. It reads layouts
produced by MIT EQuS's open-source HAL package and reports, among other things, the chip area where an
impact would erase the support of a logical operator. No decoder can recover from such an erasure, even
one told the footprint. In the first sweep (35 HAL layouts of five codes), layouts of nearly equal hardware
cost differ several-fold in that area. A seeded sweep of 150 layouts shows that picking the least-exposed
layout within 2% of the cheapest one's cost lowers that area for two of three codes at no hardware cost
([first sweep](results/hal_rise_sweep_run45184044366.md), [seeded sweep](results/hal_rise_sweep_run45326532716.md)). HAL is an optional, pinned dependency, and Breakwater never imports it outside the
adapter. HAL-RISE is an independent PACER initiative, not an EQuS project. See
[docs/projects/HAL_RISE.md](projects/HAL_RISE.md).

## M3 and M4: second operation and fabricate-once study

M3 asks whether the typed rule keeps its advantage on a second lattice-surgery operation: the simulator's
three-patch chain (two sequential ZZ merges) at d = 9, through the same noise, burst, readout and decoder
pipeline as the CNOT study (`chain_campaign.py`). Four layouts with identical budgets (typed, shallow,
memory, universal) share every event, onset and trajectory seed. The protocol
([protocols/m3_chain3_d9.json](../packages/breakwater-pacer/src/breakwater_pacer/protocols/m3_chain3_d9.json)) was frozen before any trajectory: 2,400 fresh
events, 4,096 shots, D0 and F, and one decision rule on the shallow-minus-typed difference under D0.

That decision selects M4's form. If the typed advantage holds, M4 is the fabricate-once study
([protocols/m4_fabricate_once.json](../packages/breakwater-pacer/src/breakwater_pacer/protocols/m4_fabricate_once.json)): one typed pattern fixed across four
programs on the same chip (the M3 program, reversed order, back-to-back merges, long merges), with a
certificate that typed beats or stays within 10% of each budget-matched alternative in every program.
Otherwise M4 is the sensing study ([protocols/m4_sensing.json](../packages/breakwater-pacer/src/breakwater_pacer/protocols/m4_sensing.json)): how accurately
an impact must be localised for an event-informed decoder to keep half the oracle decoder's gain. Neither
form has EQuS input, and both say so in their results.

`breakwater research m3`, `breakwater research m4` and `breakwater research status` run all of it resumably on one machine
(`campaigns.py`; walkthrough in [research/experiments/m3/README.md](../research/experiments/m3/README.md)); `m3_analysis.py` and
`m4_analysis.py` hold the frozen analyses, and `breakwater research report` turns whatever results exist into the
[decision report](results/decision_report.md).

## M3 and M4 results

The typed advantage held on a second operation. On the three-patch chain at d = 9, shallow/typed was 2.22
(1.89–2.61) under the deployable decoder, so M4 ran as the fabricate-once study. One fabricated typed
pattern was lower than shallow and memory layouts on all four programs of the suite (simultaneous level
99.4%), retaining 58–82% of the benefit of protecting every ancilla. The open model, independent of
PACER's simulator, agrees in direction for the three-patch measurement. See
[docs/results/M3_M4.md](results/M3_M4.md) and the regenerated
[decision report](results/decision_report.md).

## Measured burst ranges

`breakwater research anchor` restricts the robustness map to the ranges that published impact measurements support
(McEwen et al. 2022 and 2024, Kurilovich et al. 2025, Harrington et al. 2025, Li et al. 2025). At PACER's 1 µs
cycle, measured bursts that matter for QEC last at least 10 rounds. Only excitation bursts are as short as
the 5-round cell, which is where the reversal sat that did not replicate. Measured footprints span about half
to twice PACER's nominal one. Inside these ranges the verdicts stay as they were: typed beats priority
throughout, and the other comparisons stay unresolved. The measurements also point to a mechanism PACER's
model leaves out. Correlated phase errors persist on strongly gap-engineered qubits, so a stronger gap does
not remove them. The open model includes them (`p_phase`). See
[docs/results/measured_ranges.md](results/measured_ranges.md).

## Evidence certificates

`breakwater certify` writes a hash-linked record of a result folder: every input and output file, the frozen
protocol's hash, the software commit, and a digest of the analysis output. `breakwater check FOLDER
--recompute` confirms with one command that nothing changed and that the analysis reproduces the result. The
M3 and open-model workflows certify what they produce. Format: [docs/FORMATS.md](FORMATS.md).

## Benchmark

`breakwater bench` has two tracks on seven frozen open-model scenarios. The layout track scores any
protection layout, given as a Python function under the typed band's budget, against typed, shallow and no
protection. The decoder track scores any deployable decoder by how much of the gap between the background
decoder and the oracle it closes; the reference is E, a decoder that estimates the burst from the syndrome.
`bench validate` recomputes a run's scores from its stored per-event results, and `bench leaderboard` ranks
validated runs. Only `pip install breakwater-qec[open]` is needed. See [docs/BENCHMARK.md](BENCHMARK.md).

## Start here

`pip install "breakwater-qec[open]"`, then run the tutorials in [examples/](../examples): bursts in any
circuit (01), fitting bursts to detection events (02), burst-aware decoding (03), and scoring your own
layout on the benchmark (04). Each runs in under a minute on a laptop. Contributing:
[CONTRIBUTING.md](../CONTRIBUTING.md).

## Bursts for any Stim circuit, fitted to data

`stim_burst.add_burst` adds impact bursts to any Stim circuit with qubit coordinates. It covers relaxation
errors that protection reduces, phase errors that it does not, and measurement flips, each decaying in
space and time. `breakwater fit-bursts` finds bursts in recorded detection events and measures each one:
decay time, footprint, detectors affected, peak strength, and the phase versus bit-flip split. It then
returns a calibrated burst model for `add_burst`. Its threshold is set from the circuit for a chosen
false-alarm count. `burst_presets` holds sourced, physical-unit presets from published devices (Sycamore
2022, Willow 2024, gap-engineered 2025, and two rate measurements) and converts them to any circuit's
units. Burst-aware decoding reweights a once-built model per candidate burst, 50 to 100 times faster than
rebuilding Stim's error model, which makes it practical at d = 11 and on 1,000-round circuits. `research/experiments/burst_fit/google_2024.py` runs it on Google's public 2024 below-threshold
data. See [docs/BURSTS.md](BURSTS.md).

## Ingesting results

`breakwater research ingest RESULTS` reads a checkout of the `results` branch, checks the evidence certificate of
each part and refuses any part whose certificate fails. It then regenerates the decision report, the
campaign status, the open-model-against-PACER table, the benchmark table and the HAL refinement page, and
writes a manifest naming every source. The open-model comparison (`model_comparison.py`) pairs each
open-model configuration with its nearest PACER result and judges direction only.

## Regeneration tests

`breakwater research verify` checks the analysis. `breakwater research regenerate` checks the simulation: it reruns a fixed
sample of the protection-count sweep (the first 8 events of the highest-dose stratum, `n117|typed` and
`n168|shallow`, both input modes, the archived seeds) through PACER's frozen `p1core.py` and simulator, then
compares new and archived failure counts.

Exact agreement is not expected, because Stim's seeded sampling differs across machines; PACER's own
6 November control rerun did not reproduce histograms bit for bit. The comparison is therefore
statistical: an exact pooled binomial test and a per-task dispersion test, each at alpha = 0.001. The run
also checks the frozen source hashes, the frozen readout lookup tables in `research/regeneration/`, and that every
layout mask reproduces its recorded hash.

```bash
pip install numpy==2.3.5 scipy stim==1.16.0 pymatching==2.4.0
breakwater research regenerate --sim /path/to/waveguide-please --out regeneration-report.json
```

The simulator is in a private repository, so the `regenerate` workflow needs a repository secret
`PACER_RESEARCH_TOKEN` (a fine-grained token with read-only Contents access to
`Noro-Official/waveguide-please`). Without it the workflow is skipped with a notice. It runs on demand,
weekly, and when the regeneration code changes.

## Layout

```
src/breakwater_qec/
  events.py       EventBank: impacts, strata, population weights, file hash
  records.py      TaskTable: per-event counts by (arm, decoder, mode), checksum-verified loading
  information.py  InformationSet and DecoderSpec: what each decoder knew; oracle is never deployable
  bootstrap.py    Stratified, event-paired bootstrap (PACER publication method, bit-for-bit)
  estimands.py    Excess risk (worse input mode) and contrasts with status and uncertainty scope
  archive.py      Reads the PACER reproducibility archive without copying it
  golden.py       Stored-data checks against the archived analyses
  robustness.py   Robustness map: nominal and simultaneous intervals, frontiers, admissible sets
  coupling.py     Measured shot-level coupling between arms from per-shot records
  headroom.py     Exact Bayes risks by information set; campaign block / warn / go / unknown
  operations.py   Annotated lattice-surgery operations (CNOT, multi-patch parity); static exposure maps
  chain_campaign.py  M3/M4 workload: the three-patch chain in the P1 pipeline; programs; estimated-event decoders
  m3_analysis.py  M3 frozen analysis and pilot cost; m4_analysis.py: fabricate-once certificate, sensing curve
  physics_ranges.py  Published burst measurements and the robustness-map ranges they support
  certify.py      Evidence certificates: hash-linked inputs, protocol, software and result digest
  stim_burst.py   Bursts (relaxation, phase, measurement) for any Stim circuit with qubit coordinates
  burst_presets.py  Published bursts in physical units (sourced) and conversion to circuit units
  burst_reweight.py Map burst locations to error-model edges once; reweight per burst
  burst_fit.py    Find and measure bursts in time-ordered detection events; null threshold; calibrated model
  open_model/     Stim lattice-surgery compiler, burst noise (incl. phase errors), layout study, benchmark
  hal_rise/refine.py  Exposure-aware placement refinement at fixed coupler length
  hal_rise/       HAL-RISE subproject: placed-code format, burst erasure exposure, protection, HAL adapter
  rerun.py        Targeted reruns and frozen confirmatory studies through the native simulator
  regenerate.py   Reruns sampled archived tasks through the native simulator; statistical comparison
  cli.py          `verify`, `robustness`, `coupling`, `headroom`, `exposure`, `hal-rise`, `m3`, `m4`, `status`, `report`, `regenerate`, `confirm`
research/regeneration/
  frozen_readout_tables/   Readout lookup tables frozen by the d = 13 validity study, with SHA-256 sums
  fixtures/                Stage-13 information diagnostic (d = 3 witness study), with provenance
packages/breakwater-pacer/src/breakwater_pacer/protocols/  Frozen confirmatory protocols, committed before their data exist
```

## Next steps

See [docs/DESIGN.md](DESIGN.md) for the full plan. In order:

1. Run M3 and the M4 form it selects (below). Code, protocols and analyses are ready and tested on
   synthetic data; the simulation has not run yet.
2. Paired shot resampling for decoder-vs-decoder contrasts, where arms share shots.
3. Publish the population export alongside the reproducibility package so CI can check it.

## License

MIT. The PACER archive this reads is distributed under its own licenses (see that repository).

## Reliability and power

`breakwater reliability` turns a burst rate and a layout's per-burst failure probability into the
probability that a computation survives, with intervals from measured inputs. `breakwater power` says how
many shots or bursts an experiment needs. See [docs/RELIABILITY.md](RELIABILITY.md).
