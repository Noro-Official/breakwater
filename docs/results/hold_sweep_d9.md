# Hold-length sweep at d = 9 (open model, T6 report channel)

> **Model caveat.** This ran on Breakwater's own open-model CNOT (`operations.cnot`), not PACER V14's
> simulator. Its background failure rate is far higher than V14's, so read the shape of the result, not its
> size. See "What it does not show" below.

The sweep was run with and without the T6 channel. The settings are the Z basis, SI1000-like background
p = 1e-3, and correlated matching on the background-only model. T6 is q(t) = 0.16 exp(-(t + 2)/30), applied to the 10 new ZZ seam tracks only.
Every count is block failures out of 4,096 shots, and all of them land on the second Z observable. The raw
output is in `hold_sweep_d9.json`.

| hold | held B, T6 | held B, background | B excess from T6 | wait C, T6 | wait C, background | C excess from T6 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 187 | 167 | 20 | 582 | 145 | 437 |
| 20 | 241 | 230 | 11 | 700 | 214 | 486 |
| 30 | 326 | 317 | 9 | 744 | 286 | 458 |
| 50 | 427 | 448 | -21 | 875 | 454 | 421 |

Standard A: 570 failures with T6, 77 without.

Theory (`breakwater hold need -d 9`): the seam needs 16 ZZ reports for parity risk 1e-3 and 26 for 1e-6.
A +10 hold gives 19. After a split, no detector-only decoder can do better than 3.01% on this channel
(V14 Sec. IV.B).

What this shows:

- **+10 already removes the readout part of the gain.** From +10 onward, B's excess over background is
  within Poisson noise of zero (about ±20 failures). A 50-round hold adds nothing on this channel.
- **Holding longer costs exposure.** B's background failures grow from 167 to 448 between +10 and +50, so
  B fails less at +10 (187) than at +50 (427). The best B/C ratio, 0.32, comes at the shortest hold tested.
- **The split arm stays above the floor.** C's excess from T6 (421-486, about 10-12%) stays above the 3.01%
  floor at every hold, as the floor requires.

What it does not show: this is Breakwater's independent open-model CNOT, not V14's simulator. Its
background failure rate is far higher (77 of 4,096 standard gates, against V14's held arm with one failure
in 4,096 on T6). The exposure cost of holding is therefore exaggerated here, so read the shape of the
result, not its size. There is no radiation burst in this run, only the T6 report channel, as in V14's T6
experiment. The decisive version is the same sweep in V14's own pipeline and under its burst model.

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

The counts were first produced on the author's machine and then reproduced exactly, shot for shot, on a
second machine with:

| package | version |
| --- | --- |
| Python | 3.12.3 (Linux x86_64) |
| breakwater-qec | 0.13.0 plus this branch |
| stim | 1.16.0 |
| pymatching | 2.4.0 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |

The two runs took about 2.5 minutes together on 4 cores. Stim's samplers are deterministic for a given seed
and Stim version but are not promised to give the same shots across Stim versions or CPU instruction sets,
so another version may give different counts with the same statistics.
