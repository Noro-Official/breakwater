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
- On one CPU core, Fusion Blossom's serial solver takes about 35 to 95 times longer per shot than PyMatching
  when the weights stay the same, so PyMatching is far faster when one reweighted matcher serves many shots,
  and for decoder E with its cached matchers (4 to 19 times).
- When every shot needs its own weights, Fusion Blossom is 1.4 to 2.1 times faster, because PyMatching has to
  build a new matcher and set up its solver for each one. Most of the remaining time on both sides is
  Breakwater computing the new edge probabilities in NumPy, not the matching.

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
| 5 | willow_fit_p0.05 | 969 of 1622 | 2.4 ms | 7 us | 0.7 ms | 250 us | 1.7 ms | 1.2 ms |
| 5 | short_local | 609 of 1622 | 2.3 ms | 5 us | 0.6 ms | 171 us | 1.6 ms | 1.0 ms |
| 7 | willow_fit_p0.05 | 2778 of 4918 | 6.7 ms | 15 us | 1.6 ms | 871 us | 4.5 ms | 3.0 ms |
| 7 | short_local | 2045 of 4918 | 6.4 ms | 11 us | 1.4 ms | 548 us | 4.3 ms | 2.5 ms |
| 9 | willow_fit_p0.05 | 6047 of 11022 | 15.6 ms | 32 us | 3.5 ms | 2557 us | 10.2 ms | 6.6 ms |
| 9 | short_local | 4018 of 11022 | 16.1 ms | 21 us | 3.3 ms | 1278 us | 10.6 ms | 5.0 ms |
| 11 | willow_fit_p0.05 | 11208 of 20798 | 31.1 ms | 47 us | 6.5 ms | 4392 us | 21.3 ms | 12.6 ms |
| 11 | short_local | 8598 of 20798 | 35.1 ms | 34 us | 6.5 ms | 2972 us | 21.9 ms | 10.6 ms |

Time, no trigger (whole run over all burst shots, per shot, cold caches):

| d | burst | PyMatching | Fusion Blossom | of which candidate scoring |
|---|---|---|---|---|
| 5 | willow_fit_p0.05 | 20 us | 265 us | 1 us |
| 5 | short_local | 23 us | 191 us | 1 us |
| 7 | willow_fit_p0.05 | 54 us | 880 us | 3 us |
| 7 | short_local | 82 us | 518 us | 5 us |
| 9 | willow_fit_p0.05 | 133 us | 2576 us | 6 us |
| 9 | short_local | 259 us | 1177 us | 13 us |
| 11 | willow_fit_p0.05 | 273 us | 4769 us | 13 us |
| 11 | short_local | 724 us | 2729 us | 33 us |

Correction weights: 2560 shots checked; largest gap 0.0026 in units of log((1-p)/p); 0 over 0.05.

"New matcher" includes the solver setup PyMatching does on its first decode (about 5 ms at d = 9).
"New burst for one shot" builds or reweights and then decodes a single shot, with the two backends
alternating who goes first; it is the case of a trigger whose burst has decayed since the previous shot.
At d = 9 and 11 the failure counts are too small to compare error rates, so agreement rests on the
predictions themselves.

## Where it does not fit cleanly

- Integer weights. Fusion Blossom needs integer edge weights (even, since dual variables move in half steps).
  Weights are log((1 - p) / p) times 1000, rounded. At 100 and 10,000 units the results were the same; at
  10 units predictions changed.
- One edge per vertex pair. Where Breakwater's model has parallel edges, the lightest one is used for that
  burst and its observables are reported (PyMatching's default merge). The surface-code circuits here have
  none, so this path is tested only on a constructed example.
- Large weight lists. A burst's tail is long range, so it changes about half of all edges even when it hits
  one corner (11,208 of 20,798 at d = 11). They are passed as a Python list per shot; at d = 9 building that
  list took about 0.25 ms of a 3.8 ms shot. Dropping very small changes would shorten it, but then the graph
  would differ from PyMatching's, so it is not done here.
- No batch call with weights. Fusion Blossom's batch Stim interface takes no weights, so decoding is a
  Python loop over shots. PyMatching's per-shot Python loop was within a few microseconds of its batch call,
  so the loop is not what makes Fusion Blossom slower here.
- One virtual vertex per boundary edge. With a single shared boundary vertex, Fusion Blossom was about 1.4
  times slower; the matchings are the same either way.
- Only `SolverSerial` was tried, the fair match for single-threaded PyMatching. The parallel solver was not.

## What it suggests for Micro Blossom

The interface Micro Blossom would need is the one used here: a fixed graph, defects plus changed weights
per shot. With the solve itself taking microseconds, the time per shot would come from computing the new
weights (0.6 to 6.5 ms here, in NumPy) and loading them, so both would need to move closer to the hardware,
for example a table of precomputed weights per candidate burst as decoder E already uses.
