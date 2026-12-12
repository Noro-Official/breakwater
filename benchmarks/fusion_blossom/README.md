# Burst-aware decoding on Fusion Blossom against PyMatching

Yue Wu (Yale) pointed out that Fusion Blossom takes new edge weights with each syndrome
(`SyndromePattern(dynamic_weights=...)`). `breakwater_qec.fusion_decoding` uses that for burst-aware
decoding: one solver per circuit, and each shot carries the weights of the edges the burst changed. This page
compares it with Breakwater's burst-aware PyMatching on the same shots.

    pip install -e ".[fusion]"
    python benchmarks/fusion_blossom/compare.py --out results.json

## Short version

- The per-shot weight interface fits as is. Weights go in with the syndrome, `clear()` restores the
  burst-free graph, and only changed edges need to be sent. Nothing in Breakwater had to be worked around
  beyond the points under "Where it does not fit cleanly".
- Accuracy is the same. Both backends are exact minimum-weight matching on the same graph; over 64,000
  burst shots the predictions differed on 2, and the correction weights agree to rounding.
- On one CPU core, Fusion Blossom's serial solver takes about 30 to 100 times longer per shot than PyMatching
  when the weights stay the same, so PyMatching is far faster when one reweighted matcher serves many shots,
  and for decoder E with its cached matchers (3 to 18 times).
- When every shot needs its own weights, Fusion Blossom is 1.5 to 2.8 times faster, because PyMatching has to
  build a new matcher and set up its solver for each one. The gap grows with distance. Most of the remaining
  time on both sides is Breakwater computing the new edge probabilities in NumPy, not the matching.

## Setup

Stim rotated surface-code memory (X basis), 3d rounds, 0.1% circuit noise. Two burst templates: example
08's burst (the Willow archive fit, 517 us decay and about 35 qubits, 5% depolarising at a 1.1 us cycle),
which lasts far longer than a shot, and a short local burst (3 coordinate units, 8-round decay, 10%) that
starts and fades inside the shot. 16 bursts per setting at random impact points and onsets, 500 shots each;
4,000 burst-free shots for decoder E. Single thread, fusion-blossom 0.2.13, PyMatching 2.4.0, Stim 1.16.0,
Python 3.13, x86-64 cloud container (wall clock, so expect some noise). Raw numbers: `results.json`.

## Results

Same shots, burst known (trigger). Logical failures:

| d | burst | shots | burst-blind PyMatching | burst-aware PyMatching | burst-aware Fusion Blossom | shots where predictions differ |
|---|---|---|---|---|---|---|
| 5 | willow_fit_p0.05 | 8000 | 234 | 149 | 149 | 0 |
| 5 | short_local | 8000 | 160 | 117 | 116 | 1 |
| 7 | willow_fit_p0.05 | 8000 | 44 | 28 | 28 | 0 |
| 7 | short_local | 8000 | 24 | 17 | 17 | 0 |
| 9 | willow_fit_p0.05 | 8000 | 15 | 3 | 3 | 0 |
| 9 | short_local | 8000 | 2 | 1 | 1 | 0 |
| 11 | willow_fit_p0.05 | 8000 | 2 | 2 | 2 | 0 |
| 11 | short_local | 8000 | 0 | 0 | 0 | 0 |

Same shots, no trigger (decoder E, same candidate picked by both). Logical failures:

| d | burst | candidates | PyMatching | Fusion Blossom | predictions differ | burst-free shots: failures PM / FB, shots that left quiet decoding |
|---|---|---|---|---|---|---|
| 5 | willow_fit_p0.05 | 27 | 168 | 167 | 1 | 0 / 0 of 4000; 83 |
| 5 | short_local | 64 | 129 | 129 | 0 | 1 / 1 of 4000; 79 |
| 7 | willow_fit_p0.05 | 48 | 30 | 30 | 0 | 0 / 0 of 4000; 81 |
| 7 | short_local | 180 | 18 | 18 | 0 | 0 / 0 of 4000; 79 |
| 9 | willow_fit_p0.05 | 75 | 6 | 6 | 0 | 0 / 0 of 4000; 86 |
| 9 | short_local | 294 | 2 | 2 | 0 | 0 / 0 of 4000; 82 |
| 11 | willow_fit_p0.05 | 108 | 2 | 2 | 0 | 0 / 0 of 4000; 76 |
| 11 | short_local | 448 | 0 | 0 | 0 | 0 / 0 of 4000; 76 |

Time, burst known (medians, single thread):

| d | burst | edges changed | PM: new matcher | PM: decode per shot | FB: new weights | FB: decode per shot | new burst for one shot: PM | new burst for one shot: FB |
|---|---|---|---|---|---|---|---|---|
| 5 | willow_fit_p0.05 | 969 of 1622 | 1.8 ms | 5 us | 0.5 ms | 170 us | 1.4 ms | 0.9 ms |
| 5 | short_local | 609 of 1622 | 1.8 ms | 4 us | 0.5 ms | 125 us | 1.4 ms | 0.9 ms |
| 7 | willow_fit_p0.05 | 2778 of 4918 | 5.3 ms | 12 us | 1.0 ms | 681 us | 4.2 ms | 2.2 ms |
| 7 | short_local | 2045 of 4918 | 5.3 ms | 9 us | 1.0 ms | 459 us | 4.3 ms | 1.8 ms |
| 9 | willow_fit_p0.05 | 6047 of 11022 | 13.0 ms | 25 us | 2.0 ms | 2036 us | 9.8 ms | 4.8 ms |
| 9 | short_local | 4018 of 11022 | 13.3 ms | 16 us | 2.0 ms | 1073 us | 10.5 ms | 3.7 ms |
| 11 | willow_fit_p0.05 | 11208 of 20798 | 24.2 ms | 34 us | 3.2 ms | 3356 us | 15.6 ms | 8.4 ms |
| 11 | short_local | 8598 of 20798 | 33.6 ms | 30 us | 4.1 ms | 2587 us | 23.6 ms | 9.0 ms |

Time, no trigger (whole run over all burst shots, per shot, cold caches):

| d | burst | PyMatching | Fusion Blossom | of which candidate scoring |
|---|---|---|---|---|
| 5 | willow_fit_p0.05 | 16 us | 190 us | 1 us |
| 5 | short_local | 17 us | 119 us | 1 us |
| 7 | willow_fit_p0.05 | 47 us | 709 us | 3 us |
| 7 | short_local | 76 us | 417 us | 5 us |
| 9 | willow_fit_p0.05 | 115 us | 2086 us | 6 us |
| 9 | short_local | 209 us | 845 us | 9 us |
| 11 | willow_fit_p0.05 | 221 us | 3550 us | 10 us |
| 11 | short_local | 639 us | 1892 us | 21 us |

Correction weights: 2560 shots checked; largest gap 0.0026 in units of log((1-p)/p); 0 over 0.05.

"New matcher" includes the solver setup PyMatching does on its first decode (about 5 ms at d = 9).
"New burst for one shot" builds or reweights and then decodes a single shot, with the two backends
alternating who goes first; it is the case of a trigger whose burst has decayed since the previous shot.
At d = 9 and 11 the failure counts are too small to compare error rates, so agreement rests on the
predictions themselves.

## Changes since the first run

The first version of this page (commit 81c0041) built each burst's list of changed weights with a Python
loop and always ran the parallel-edge merge. The list is now built with NumPy, and the merge is skipped when
a graph has no parallel edges, as these surface-code graphs don't. It takes 0.5 to 4.1 ms instead of 0.6 to 6.5 ms (about
1.6 to 2 times faster at d = 9 and 11), which moved "new burst for one shot" from 1.4 to 2.1 times in Fusion
Blossom's favour to 1.5 to 2.8 times. Nothing on the PyMatching side changed. Wall-clock times for both
backends also moved between the two runs, PyMatching's by up to about 25%, so small differences are noise.
Failure counts and predictions are the same as in the first run.

## Where it does not fit cleanly

- Integer weights. Fusion Blossom needs integer edge weights (even, since dual variables move in half steps).
  Weights are log((1 - p) / p) times 1000, rounded. At 100 and 10,000 units the results were the same; at
  10 units predictions changed.
- One edge per vertex pair. Where Breakwater's model has parallel edges, the lightest one is used for that
  burst and its observables are reported (PyMatching's default merge). The surface-code circuits here have
  none, so this path is tested only on a constructed example.
- Large weight lists. A burst's tail is long range, so it changes about half of all edges even when it hits
  one corner (11,208 of 20,798 at d = 11). They are passed as a Python list per shot; at d = 9 building that
  list took about 0.25 ms of a 3.8 ms shot. Dropping changes smaller than a few weight units hardly shortened
  the list and saved no time, and it would make the graph differ from PyMatching's, so it is not done.
- No batch call with weights. Fusion Blossom's batch Stim interface takes no weights, so decoding is a
  Python loop over shots. PyMatching's per-shot Python loop was within a few microseconds of its batch call,
  so the loop is not what makes Fusion Blossom slower here.
- One virtual vertex per boundary edge. With a single shared boundary vertex, Fusion Blossom was about 1.4
  times slower; the matchings are the same either way.
- Only `SolverSerial` was tried, the fair match for single-threaded PyMatching. The parallel solver was not,
  since a multi-threaded Fusion Blossom against single-threaded PyMatching would not be a like-for-like
  comparison.

## What it suggests for Micro Blossom

The interface Micro Blossom would need is the one used here: a fixed graph, defects plus changed weights
per shot. With the solve itself taking microseconds, the time per shot would come from computing the new
weights (0.5 to 4 ms here, in NumPy) and loading them, so both would need to move closer to the hardware,
for example a table of precomputed weights per candidate burst as decoder E already uses.
