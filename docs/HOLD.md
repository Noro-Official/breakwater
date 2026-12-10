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

A simple detection-count trigger, calibrated to fire on 1% of burst-free gates, kept only 27% of the
benefit at d = 9 because it caught only the strongest bursts. A better trigger is the main open problem.

### What it costs

`hold.cost(d, hold, bursts_per_minute, false_triggers_per_burst, cycle_us)`: a held CNOT at d = 15 takes
1.8 times as long as a standard one; at one burst per minute and a 1 µs cycle the hold spends about 1e-6 of
runtime, and each false trigger costs one more hold. On burst-free gates the hold added no measurable
failures at d = 15 (0 against 0 in 10⁶ shots); at d = 9 it pays for itself up to about 117 false triggers per
real burst.

## Limits

All bursts come from one phonon-transport model of one device geometry, with dephasing added as a
parameter. One CNOT layout was tested, mostly with known onset. Results are simulations, not hardware
validation. `hold` turns these results into a schedule and a check; it does not extend them.
