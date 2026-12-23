# Hold-length sweep at d = 9 (open model, T6 report channel)

> **Corrected on 23 December 2026.** The first version of this page (16 December) ran on an open-model CNOT
> with a detector bug, fixed in PR #19: some single faults fired three detectors, matching decoded them
> wrongly, and every arm failed far too often with no burst at all. That version concluded that longer holds
> cost exposure (167 to 448 background failures between +10 and +50). **That conclusion was wrong.** On the
> fixed model, with the same seed and shots, background failures are 0 or 1 in 4,096 in every arm.

> **Model caveat.** This ran on Breakwater's own open-model CNOT (`operations.cnot`), not PACER V14's
> simulator.

The sweep was run with and without the T6 channel. The settings are the Z basis, SI1000-like background
p = 1e-3, and correlated matching on the background-only model. T6 is q(t) = 0.16 exp(-(t + 2)/30), applied
to the 10 new ZZ seam tracks only. Every count is block failures out of 4,096 shots. The raw output is in
`hold_sweep_d9.json`.

| hold | held B, T6 | held B, background | wait C, T6 | wait C, background |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 27 | 0 | 451 | 0 |
| 20 | 1 | 0 | 503 | 0 |
| 30 | 0 | 0 | 512 | 0 |
| 50 | 0 | 0 | 494 | 0 |

Standard A: 505 failures with T6, 1 without.

Theory (`breakwater hold need -d 9`): the seam needs 16 ZZ reports for parity risk 1e-3 and 26 for 1e-6.
A +10 hold gives 19. After a split, no detector-only decoder can do better than 3.01% on this channel
(V14 Sec. IV.B).

What this shows:

- **Holding removes the readout failures.** Held failures fall from 505 (no hold) to 27 at +10, 1 at +20 and 0 at
  +30 and +50.
- **Waiting after a split does not.** C stays at 451 to 512 failures (11 to 12.5%) at every hold, above the
  3.01% floor, as the floor requires.
- **No exposure cost is visible.** With 0 background failures in 4,096 shots, the 95% upper limit is about
  0.07% per arm (rule of three), so a cost below that would not be seen here.

What it does not show: there is no radiation burst in this run, only the T6 report channel, as in V14's T6
experiment, and it is one simulated device model.

## How to reproduce

Two commands, both with the default seed 2026121501:

```
breakwater hold sweep -d 9 --holds 10,20,30,50 --p 0.001 --shots 4096 --basis Z --seed 2026121501 --out t6.json
breakwater hold sweep -d 9 --holds 10,20,30,50 --p 0.001 --shots 4096 --basis Z --seed 2026121501 --no-report-channel --out background.json
```

`hold_sweep_d9.json` holds the two outputs under `t6` and `background`, each with its `provenance` block.
Each arm samples with its own seed, seed + k: the standard arm uses k = 0, and hold number i (counting from
0) uses k = 1 + 2i for the held arm and k = 2 + 2i for the split-and-wait arm. The theory numbers (floor and
required hold) are deterministic.

The corrected counts were produced with:

| package | version |
| --- | --- |
| Python | 3.13 (Linux x86_64) |
| breakwater-qec | main after PR #19, plus the matching check |
| stim | 1.16.0 |
| pymatching | 2.4.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |

The two runs took about 2.5 minutes together on 2 cores. Stim's samplers are deterministic for a given seed
and Stim version but are not promised to give the same shots across Stim versions or CPU instruction sets,
so another version may give different counts with the same statistics.
