# Burst-robustness benchmark

Breakwater's benchmark asks one question of a protection layout. You may harden B ancillas against impact
bursts, where B is the size of the typed band. Which B should you pick? It runs on the open model
(`breakwater_qec.open_model`, Stim plus PyMatching), so anyone can run it without PACER's simulator.

## Install

The benchmark needs only the open model, not PACER's simulator:

```
pip install "breakwater-qec[open] @ git+https://github.com/Noro-Official/breakwater"
```


## Submitting a layout

A submission is a Python function:

```python
def my_policy(op, budget):
    """op: breakwater_qec.operations.Operation; return at most `budget` ids from op.protectable."""
    ...
```

Run it with

```
breakwater bench run --policy mypkg.layouts:my_policy --tier quick --out bench_mine
breakwater bench table bench_mine
```

The function sees the operation's geometry, roles and merge schedule (`op.coordinates`, `op.role`,
`op.merges`, `op.merge_only`, `op.protectable`), and nothing about the events. The run refuses a layout that
exceeds the budget or protects a site outside `op.protectable`. The built-in references are `builtin:typed`,
`builtin:shallow` and `builtin:universal`. Universal protects every ancilla, so it exceeds the budget and
serves only as a ceiling.

## Submitting a decoder

The decoder track fixes the typed layout and asks how much of the gap between the background decoder D0 and
F, matching with the realised burst's error model, a deployable decoder can close. F is a reference, not
an optimal bound. Matching with the true model is not Bayes-optimal, so a decoder can beat F, and scores
above 1 are possible. A submission is a factory:

```python
def make_decoder(experiment, arm, basis):
    """Return an object whose decode_batch(detection_events) returns predicted observable flips."""
    ...
```

It may use what is known at design time: `experiment.compiled[basis]` (the circuit), `experiment.p`
(background noise), `experiment.layouts[arm]`, `experiment.burst` (the burst model's form and nominal
strengths) and `experiment.d0(basis)`. It must not use the realised impact position or onset, which the
benchmark never passes to it. Run

```
breakwater bench run-decoder --decoder mypkg.dec:make_decoder --tier quick --out bench_dec
```

Score per scenario: (fail_D0 − fail_submission) / (fail_D0 − fail_F), with a paired event-bootstrap
interval; 0 is no better than D0 and 1 matches realised-event matching. When the gap fail_D0 − fail_F is
not clearly positive (its point estimate is not, or more than 2.5% of resamples are not), the scenario is
reported as unresolved rather than as a ratio of noise. The reference is `builtin:E`, the estimated-event
decoder in `open_model/decoders.py`. E scores each shot's detection events against a grid of candidate
bursts by a likelihood ratio, and decodes with the best candidate's model. Its switching threshold is
calibrated on quiet shots, so on burst-free shots it matches D0 (within 1% at d = 3). In a d = 3 trial on the
central CNOT scenario (quick tier, dev split) it closed 40% of the gap (95% interval 6% to 61%).

## Checking and ranking runs

`breakwater bench validate RUN` recomputes every score, interval and resolution flag from the per-event
results stored in `bench.json`. It checks each scenario's configuration against the frozen one, the number
of events, and the recorded budget against the scenario's typed band. Each layout is checked against its
hash, the budget and the operation's protectable sites. `breakwater bench leaderboard RUN ...` ranks
validated, complete, full-tier, test-split runs by the recomputed scores, never stored headlines. A run's
score is its mean over resolved scenarios, shown with how many resolved. The leaderboard lists the runs it
left out with the reason.

Two limits for competitive use. The test split's seeds are public, and a submission's code runs on the
scorer's machine. The leaderboard is a record of honest runs, not a contest a determined entrant could not
game. A hosted scorer with private seeds and sandboxed execution would be needed for that. Every run records the
SHA-256 of the file defining the submission and the Breakwater version, so a score names the exact code.

## Scenarios

| scenario | what changes from the central model |
|---|---|
| cnot_central | CNOT by lattice surgery, burst footprint 2 mm, decay 5 rounds |
| cnot_small_footprint | footprint 1 mm |
| cnot_large_footprint | footprint 4 mm |
| cnot_reports_only | the burst flips measurement reports only |
| cnot_long_burst | decay 20 rounds |
| cnot_phase_errors | adds the correlated phase errors measured on gap-engineered qubits, which protection does not remove |
| parity3_central | three-patch parity measurement |

The burst parameters behind each scenario are in `open_model/study.py`. Their link to published measurements
is in [results/measured_ranges.md](results/measured_ranges.md).

## Scoring

Every layout of an event sees the same impact position, onset and sampler seed, so comparisons are paired.
Per scenario the score is the fraction of the burst excess that the layout removes:

    removed = (fail_none − fail_layout) / (fail_none − fail_quiet)

Failures use decoder D0 (the quiet-noise matching decoder) averaged over the two logical bases. A score of 0
means no better than no protection, and 1 means back to quiet-noise failure. When the burst excess
fail_none − fail_quiet is not clearly positive (as for the decoder track), the scenario is unresolved. Each score comes with a 95%
paired event-bootstrap interval. The run also reports the submission's failure minus typed's, with its own
interval. The headline is the mean over scenarios.

## Tiers and splits

| tier | distance | events per scenario | shots | time on one core |
|---|---|---|---|---|
| quick | 3 | 24 | 256 | about 3.5 minutes |
| full | 5 | 120 | 1,024 | several hours; run it on CI |

Use the dev split (`--split dev`) while developing. Report scores from the test split, whose events use
different seeds. Both splits are public, so the test split guards against tuning by accident, not by intent.
A reported score should state its tier and split, and come with the `bench.json` file the run writes.

## Reference results (quick tier, dev split)

These are development numbers at distance 3. They are not a reported benchmark score.

| scenario | typed removed | shallow removed |
|---|---|---|
| cnot_central | 0.26 (0.18–0.35) | 0.12 (0.02–0.23) |
| cnot_small_footprint | 0.01 (−0.23–0.18) | −0.04 (−0.24–0.14) |
| cnot_large_footprint | 0.22 (0.17–0.28) | 0.17 (0.13–0.22) |
| cnot_reports_only | 0.21 (0.07–0.34) | 0.15 (0.00–0.28) |
| cnot_long_burst | 0.18 (0.13–0.23) | 0.11 (0.05–0.16) |
| cnot_phase_errors | 0.05 (0.00–0.11) | 0.03 (−0.02–0.07) |
| parity3_central | 0.18 (0.12–0.24) | 0.17 (0.11–0.23) |
| mean | 0.16 | 0.10 |

These were rerun on 23 December 2026 after the open-model CNOT fix (PR #19). The means did not change. Runs
made with 0.13.0 or earlier should be rerun before they are compared with these.

Typed's point estimate is above shallow's in every scenario, though most intervals overlap. Neither removes much of it in the
phase-error scenario, because hardening an ancilla does nothing against phase errors there. That scenario is
included to make the limit visible.
