# Hold the merge

A burst-aware schedule for lattice-surgery CNOTs. When a radiation burst is flagged, keep the CNOT's ZZ
merge open for extra rounds while the burst decays, and only then start the XX merge. The hold uses no
extra qubits, needs no hardware change and leaves the decoder untouched. Its cost is time.

In pre-registered circuit-level simulations (E. Kim, *Holding a lattice-surgery merge restores error
suppression under radiation bursts*, 2026), failures of burst-hit CNOTs under the standard schedule showed
no resolved decrease from d = 9 to 15. With a 50-round hold they fell by Λ = 6.3 [5.1, 8.2] per distance
step, to about 230 times fewer failures at d = 15, with no measurable cost on burst-free gates at d = 15.

```bash
pip install breakwater-qec
breakwater hold reproduce            # recompute that result from the published counts; exit 0 if it checks
breakwater hold plan -d 15           # the held schedule, what it costs, and whether your case was tested
```

## Reproduce the result

`breakwater hold reproduce` (or `breakwater_qec.hold.flagship()`) recomputes the main result from the
per-impact failure counts of the pre-registered dose-matched study MB: 64 impacts per distance, matched in
peak dose across d = 9, 11, 13 and 15, each simulated under both schedules (p = 1e-3, τ = 30 rounds,
q_φ = 0.02, a matching decoder told nothing about the burst). The counts ship inside Breakwater byte for
byte as published in
[lattice-surgery-burst-protection](https://github.com/Noro-Official/lattice-surgery-burst-protection/tree/main/pacer_timing_2026-12)
and are checked against the published SHA-256 sums every time they are read.

It reports two kinds of numbers and checks each:

| Kind | What | Check |
|---|---|---|
| Frozen | Per-distance hold/normal ratios with paired 95% impact-bootstrap intervals, the distance-trend slope and its label (GROWS) | Same code path, seeds and replicate counts as the frozen analysis; must equal the published files to floating-point precision |
| Post hoc | Λ per distance step for both schedules, the d = 11-15 normal Λ and the d = 15 fold reduction | Must equal the paper's printed values to their precision. Λ was chosen after the run, and its interval is a Monte Carlo bootstrap (20,000 replicates, seed 0) |

It also recomputes the d = 9 detection-count trigger threshold (38 in both bases at 1% quiet false triggers)
from the published calibration histograms, and reports the quiet-cost labels of study QC.

```bash
breakwater hold reproduce --out flagship --plot   # hold_flagship.json, .md and Fig. 2a as .png
```

## Re-simulate published impacts

`breakwater hold rerun` re-runs one impact through the released simulator (the `pacer_simulator/` folder of
lattice-surgery-burst-protection, MIT licence) and tests the four counts (Z and X basis, standard and held)
against the published ones:

```bash
git clone https://github.com/Noro-Official/lattice-surgery-burst-protection
pip install "breakwater-qec[open]"
breakwater hold rerun -d 9 --impact 0 --simulator lattice-surgery-burst-protection
```

The simulator checks its pinned source files against the freeze hashes before it runs. The first run at a
distance builds and caches the circuits (about eight minutes at d = 9). Re-runs on another machine agree
statistically, not bit for bit, because readout tables are rebuilt and library versions differ. So each
count is compared with an exact conditional binomial test (equal shots), and the run passes at α = 0.01
after a Bonferroni correction over the four counts.

## Would the hold help on your device?

`breakwater hold assess` (or `breakwater_qec.hold.own_data.assess`) runs the hold on your own data: a
time-ordered record of syndrome detection events from your device, as per-round detection counts or as a
Stim detection-event file with its circuit.

```bash
breakwater hold assess --events run.b8 --circuit memory.stim -d 9 --out assess   # Stim detection events
breakwater hold assess --events counts.npy --detectors-per-round 80               # per-round counts
breakwater hold assess --synthetic                                                 # try it first
```

It does four things:

1. **Finds bursts** where the 3-round mean count stays 6 standard errors above the quiet baseline (taken
   from `--quiet`, or robustly from the data), and fits each burst's decay time and its peak excess
   detection probability per detector.
2. **Calibrates the trigger** on quiet gate-length stretches to `--false-trigger` (1% by default) and reports
   how many of your bursts it would have caught by the decision round, with onset two rounds before the ZZ
   merge as in the published studies.
3. **Replays bursts like yours** on a distance-d lattice-surgery CNOT under Breakwater's own open burst model
   (Stim and PyMatching, independent of PACER's simulator), with the standard and the held schedule and a
   decoder told nothing about the burst. Each replayed burst has your burst's decay time, and strength set
   by bisection so that its peak excess detection probability matches what you measured.
4. **Gives a verdict**: HOLD HELPS, HOLD HARMS or NO RESOLVED EFFECT from the held/standard failure ratio
   and its burst-bootstrap 95% interval, for always holding on a flagged burst and for holding only when the
   trigger fires, with the regime check for your measured decay time.

Your data come from the standard schedule only, so the replay is a model of what the hold does to bursts
with your measured decay and strength, not a measurement on your device. Burst footprint (`--length-mm`,
default: the whole CNOT) and dephasing (`--q-phi`, default 0) cannot be read from counts and are inputs.
At d = 9 the replay compiles its circuits in about 30 s and then takes about 30 s per burst at the default
2,000 shots per basis and schedule (one CPU core); `--no-replay` skips it.

## Your decoder under the hold

The hold changes what a decoder sees: a longer ZZ merge, and a burst that has mostly decayed by the XX merge.
`breakwater hold decoders` (`hold.compare_decoders`) samples the same bursts under both schedules and hands
every decoder the same detection events, so you can compare decoders with and without the hold, and judge
the hold under each decoder:

```bash
breakwater hold decoders -d 9 --decoder D0 --decoder BPOSD --decoder mylab.decoders:make_decoder
breakwater hold decoders --assessment assess/hold_assessment.json --decoder D0 --decoder F   # your bursts
```

Decoders use Breakwater's plug-in interface, as in the Mitten bring-your-own-decoder replay: built-ins `D0`
(PyMatching on the background error model, burst-unaware, as in the paper), `F` (PyMatching told the
realised burst: an oracle reference, marked as such and never deployable) and `BPOSD` (BP+OSD-0 from `ldpc`
on the background error model; `pip install "breakwater-qec[bposd]"`), or your own: a sinter-style decoder,
or a factory that takes a `stim.DetectorErrorModel` and returns an object with `decode_batch(detection_events)`
giving predicted observable flips, named by import path. Each decoder is built once per schedule and basis
from the background model, and the report gives each decoder's held/standard ratio with a burst-bootstrap
interval and its failures relative to the first decoder.

## Confirm Lambda: the pre-registered study

The suppression factors in the paper (hold 6.3 per distance step, standard flat) were chosen after study MB had
run. `breakwater hold confirm` runs the study that tests them on fresh impacts and one distance further,
d = 9 to 17, frozen in `src/breakwater_qec/hold/protocols/HOLD_CONFIRM_LAMBDA_01.json` (seeds, shots, burst
model, Lambda estimand, bootstrap and the pass rule) before any impact pool is drawn:

```bash
breakwater hold confirm protocol                                   # the protocol and its SHA-256
breakwater hold confirm select  --registered COMMIT                # pools and dose-matched selection (doses only)
breakwater hold confirm run     --registered COMMIT -d 17 --shard 3/16 --max-minutes 300   # resumable
breakwater hold confirm analyze                                    # Lambda for both schedules and the verdict
breakwater hold confirm timing -d 17                               # cost per impact, on non-study seeds
```

Registration is the merge: `COMMIT` is the main commit of Noro-Official/breakwater that first carried the
protocol. `select` and `run` check over the GitHub API that the commit is on main and holds the installed
protocol byte for byte, refuse a protocol whose pass rule is unset, record the commit date in every output and
refuse to start before it. Each step refuses to overwrite a finished one; `run` writes each impact as it
finishes and resumes from there. The `hold-confirm` workflow runs the whole study on GitHub Actions in shards.
It needs the released PACER simulator (see "Re-simulate published impacts").

## Schedule a CNOT

```python
from breakwater_qec import hold

s = hold.HoldScheduler(distance=15, hold=50)
print(s.held.timeline(tau=30))             # phases and the burst left at each
s.held.excess_at_xx_start(30)              # 0.11 of peak, against 0.57 without the hold
s.schedule(flagged=True)                   # CnotSchedule with the hold
```

Rounds count from 0, as in the PACER simulator: `d + 1` rounds of separate patches, the ZZ merge for `d`
rounds (`d + hold` when held), the XX merge for `d` rounds and `d` rounds after it. The published bursts start
at round `d - 1` and decay as `exp(-(t - t0)/τ)`. Every phase length can be changed (`CnotSchedule(pre=…,
zz=…, xx=…, post=…, gap=…)`).

### When to hold: triggers

`HoldScheduler.decide` takes an external flag (for example a muon detector, or the known onset of the
published studies), or per-round detection counts with a trigger. `DetectionCountTrigger` is the
syndrome-only trigger of study TI9: per shot, the largest number of detection events in any two consecutive
rounds up to the decision round, two rounds before the standard ZZ merge would end, so the held and standard
circuits are identical up to the decision. Calibrate it on burst-free shots of your own device:

```python
trigger = hold.DetectionCountTrigger.calibrate(quiet_counts, s.standard, max_false_trigger=0.01)
s = hold.HoldScheduler(15, trigger=trigger)
s.decide(counts=shot_counts)               # True where the controller should hold
```

`triggered_failures(normal, held, fired)` gives the failures of the policy "hold if fired" from paired
standard and held runs, the estimator TI9 used.

### Where the hold works

The result is conditional. `hold.regime(d, BurstConditions(...))` compares a planned use with the published
evidence:

| Condition | Benefit measured | Not supported |
|---|---|---|
| Code distance | d ≥ 11, large in every test | d = 9: did not resolve on two of three fresh banks |
| Burst amplitude (relative to the modelled plateau) | 1.0 | below about 0.85 at d = 9 the hold doubled failures |
| Burst decay time | τ = 21 to 36 rounds with a 50-round hold | a burst that lasts the whole gate (untested) |
| Burst dephasing q_φ per round | up to 0.02 at p = 1e-3 | 0.05: no resolved benefit |

A simple detection-count trigger, calibrated to fire on 1% of burst-free gates, kept only about a quarter of the
benefit at d = 9 (23.9% [11.8%, 43.6%] on a held-out bank, PACER V48). The [controller](#pause-confirm-then-hold-or-merge-again)
below keeps far more.

### What it costs

`hold.cost(d, hold, bursts_per_minute, false_triggers_per_burst, cycle_us)`: a held CNOT at d = 15 takes
1.8 times as long as a standard one; at one burst per minute and a 1 µs cycle the hold spends about 1e-6 of
runtime, and each false trigger costs one more hold. On burst-free gates the hold added no measurable
failures at d = 15 (0 against 0 in 10⁶ shots); at d = 9 it pays for itself up to about 117 false triggers per
real burst.

## Merge again

A burst that spoils the ZZ reports destroys the record of the parity, not the parity. It can be measured again at any
time before the XX merge starts, and never after that. Waiting does not bring it back, at any code distance
(PACER V48, Theorems 2 and 4). So if the patches have already separated when a burst is noticed, a second ZZ merge
still saves the gate:

```python
from breakwater_qec import operations as ops

op = ops.cnot(9, pre=10, gap=41, merge_again=9, post=9)   # merge, separate for 41 rounds, merge again for 9, then XX
```

The logical frame uses the second outcome. The compiled circuit also gets one detector that compares the two merges,
so a decoder uses both. That matters when the second merge is short or early: with 20 added rounds it cut failures
from 144 to 100 for a second merge of 9 rounds, and from 601 to 320 for one of 4 rounds. With 50 added rounds and a
full second merge it changed nothing. `compile_operation(..., link_merges=False)` leaves it out.

See it for yourself: erase every report of the first merge, then try to get the parity back.

```bash
breakwater hold recover -d 5
```

## Pause, confirm, then hold or merge again

`hold.Controller` decides in two steps. Near the end of the ZZ merge a loose test asks for a pause of 4 rounds. After
the pause a strict test either lets the gate go on or puts XX off for the full delay. An outside alert, such as a
particle detector, can ask for the pause but never for the full delay, so a false alert costs 4 rounds, not 50.

```python
from breakwater_qec import hold

c = hold.Controller(hold.Plan(distance=9), rate=1e-3)   # delay at most 1 in 1,000 burst-free gates
c.first_detectors                        # (x, y, round) of the detection events the first decision reads
c.first(events)                          # "go" or "pause", per shot
c.second(later_events)                   # "go" or "wait", per paused shot
c.recalibrate(quiet_first, quiet_second) # set the thresholds on your own burst-free gates
```

The decisions weigh each detection event by how much likelier a burst makes it, for bursts at many places and start
rounds along both seams. They use only events already measured, and only the checks that phase errors do not flip.

Share of the fixed 50-round hold's benefit kept at d = 9, in simulation ([all results](results/hold_policy.md)):

| | false delays | PACER's simulator | open model |
|---|---:|---:|---:|
| detection-count trigger | 1% | 20% [11%, 32%] | 39% [21%, 56%] |
| evidence, one decision | 1% | 70% [42%, 95%] | 63% [41%, 87%] |
| evidence with a pause | 1% | not possible there | 70% [49%, 92%] |
| evidence with a pause | 0.1% | not possible there | 69% [47%, 91%] |
| the same with an outside alert for every burst | 1% | not possible there | 96% [92%, 99%] |

What is left is mostly bursts that arrive in the last rounds of the merge, too late for any evidence.

**When holding does harm, the controller does not follow.** With 13% phase error per round, always holding raised
failures by 16% in the open model (not resolved), while the controller lowered them by 19% [2%, 33%].

```bash
breakwater hold control -d 5             # score the controller and its rivals on simulated bursts
```

**The false-delay rate a real machine needs is lower still.** At d = 9 one caught burst pays for about 100 false delays
of 50 rounds. With a burst every 100 seconds, that allows roughly one false delay in 30,000 gates. The rates tested here
are 1 in 100 and 1 in 1,000. Going from the first to the second cost almost nothing, but rarer still is untested.

**Limits.** Everything here is simulated. The open model's burst strength was set so that it fails as often as PACER's
standard gate, so the two columns are not fully independent. The pause has only run on the open model. Weak bursts caused
too few failures to say anything about them.

## Limits

All bursts come from one phonon-transport model of one device geometry, with dephasing added as a
parameter. One CNOT layout was tested, mostly with known onset. Results are simulations, not hardware
validation. `hold` turns these results into a schedule and a check; it does not extend them.

## How long to hold

The 50-round hold was fixed before the theory existed. `breakwater hold need` gives the number of ZZ reports
the seam needs under a recovering report channel, and `breakwater hold sweep` tests that prediction on the
open-model CNOT by comparing the held and split-and-wait arms at several hold lengths. See
[THEORY.md](THEORY.md).
