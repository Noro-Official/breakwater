# Burst-aware decoding on Fusion Blossom

Fusion Blossom accepts new edge weights with every syndrome. PyMatching does not: its weights are fixed when
the matcher is built. Yue Wu pointed this out, and `breakwater_qec.fusion_decoding` uses it for burst-aware
decoding. One solver is built per circuit, and each shot brings the weights of the edges a burst has changed.

On the same burst shots it gives the same predictions as Breakwater's burst-aware PyMatching. It is faster
only when every shot needs new weights, as with a burst that decays from one shot to the next: 1.5 to 2.8
times faster at d = 5 to 11 on one core. When one set of weights serves many shots, PyMatching is 30 to 100
times faster per shot.

```python
import breakwater_qec as bw
from breakwater_qec.fusion_decoding import FusionBurstMatching

fb = FusionBurstMatching(bw.drop_in.burst_model(circuit))
predictions = fb.decode_batch(detection_events, burst)
```

## Accuracy

Both backends find an exact minimum-weight matching on the same graph, so they should agree. On 64,000
burst shots one shot came out differently. Burst-blind PyMatching is shown for reference.

| d | burst | burst-blind | burst-aware PyMatching | burst-aware Fusion Blossom |
|---|---|---|---|---|
| 5 | long | 234 | 149 | 149 |
| 5 | short | 160 | 117 | 116 |
| 7 | long | 44 | 28 | 28 |
| 7 | short | 24 | 17 | 17 |
| 9 | long | 15 | 3 | 3 |
| 9 | short | 2 | 1 | 1 |
| 11 | long | 2 | 2 | 2 |
| 11 | short | 0 | 0 | 0 |

Failures out of 8,000 shots (16 bursts at random impact points, 500 shots each). "Long" is the burst fitted
to Google's 2024 Willow archive: 517 µs decay, about 35 qubits, 5% depolarising at a 1.1 µs cycle, so it
outlasts the shot. "Short" starts and fades inside the shot (8-round decay, 10%). The circuits are Stim
rotated surface-code memories with 3d rounds and 0.1% noise. Decoder E, which has no trigger and guesses the
burst from the syndrome, also agreed on all but one shot when both backends were given the same candidates.

## Is the burst-aware gain real?

The counts above are too small at d = 9 and 11 to tell, so burst-blind and burst-aware PyMatching were run
again on larger, independent samples. Intervals come from the event-paired bootstrap of PACER's publication
package: each burst is one event, and both decoders are resampled on the same shots.

| d | burst | bursts × shots | burst-blind | burst-aware | failures removed (95% interval) |
|---|---|---|---|---|---|
| 7 | long | 64 × 2,000 | 1,150 | 691 | 40% (35 to 45%) |
| 7 | short | 64 × 2,000 | 561 | 346 | 38% (30 to 47%) |
| 9 | long | 64 × 2,000 | 182 | 99 | 46% (30 to 58%) |
| 9 | short | 64 × 2,000 | 78 | 48 | 38% (11 to 61%) |
| 11 | long | 256 × 4,000 | 246 | 100 | 59% (48 to 69%) |
| 11 | short | 256 × 4,000 | 60 | 18 | 70% (50 to 86%) |

No interval reaches zero. The intervals cover sampling noise and the spread between impact points under
these burst models. They say nothing about how well the models describe real hardware.

## Speed

Medians on one core, single thread, in a cloud container.

| d | burst | edges changed | decode with fixed weights: PM / FB | new weights for one shot: PM / FB |
|---|---|---|---|---|
| 5 | long | 969 of 1,622 | 5 / 170 µs | 1.4 / 0.9 ms |
| 5 | short | 609 of 1,622 | 4 / 125 µs | 1.4 / 0.9 ms |
| 7 | long | 2,778 of 4,918 | 12 / 681 µs | 4.2 / 2.2 ms |
| 7 | short | 2,045 of 4,918 | 9 / 459 µs | 4.3 / 1.8 ms |
| 9 | long | 6,047 of 11,022 | 25 / 2,036 µs | 9.8 / 4.8 ms |
| 9 | short | 4,018 of 11,022 | 16 / 1,073 µs | 10.5 / 3.7 ms |
| 11 | long | 11,208 of 20,798 | 34 / 3,356 µs | 15.6 / 8.4 ms |
| 11 | short | 8,598 of 20,798 | 30 / 2,587 µs | 23.6 / 9.0 ms |

"New weights for one shot" means building a matcher (PyMatching, including the setup it does on its first
decode) or computing the changed weights (Fusion Blossom), then decoding one shot. Most of that time goes
into computing burst probabilities in NumPy, not into matching. Decoder E caches its matchers, so there
PyMatching is 3 to 18 times faster. Wall-clock times moved by up to 25% between runs.

## A burst that decays over many shots

After a detected impact, the burst's position is known but its strength falls from shot to shot. Instead of
new weights for every shot, both backends can store entries for a few burst ages and use the nearest one.
`cache.py` follows four impact sites through three decay times.

| d | burst-blind | exact weights | one entry per 4 shots | one entry per 16 shots | entry size: PM / FB |
|---|---|---|---|---|---|
| 7 | 166 | 95 | 93 | 97 | 1.7 MB / 22 kB |
| 9 | 39 | 21 | 21 | 22 | 3.9 MB / 48 kB |
| 11 | 6 | 2 | 2 | 2 | 7.3 MB / 88 kB |

A few entries per decay time decode as well as exact weights. A Fusion Blossom entry is a list of changed
weights about 80 times smaller than a PyMatching matcher, and 5 to 8 times faster to compute. With entries
already stored, PyMatching still decodes a shot 2.4 to 4.5 times faster.

## Limitations

Fusion Blossom needs integer weights. Weights are log((1 - p) / p) times 1000, rounded to even integers;
100 and 10,000 gave the same predictions, while 10 did not.

It also takes one edge per pair of vertices. Where the model has parallel edges, the lightest one stands for
the pair, as in PyMatching's default. The surface-code circuits here have none, so that code path is only
tested on a small constructed graph.

A burst's long tail changes about half of all edges, which are passed to Fusion Blossom as a Python list per
shot. Dropping very small changes did not save time.

Only the serial solver was used, as the fair match for single-threaded PyMatching.

## What this means for Micro Blossom

Micro Blossom would need the interface used here: a fixed graph, with defects and changed weights each
shot. Its solve takes microseconds, so the time per shot would go to computing and loading weights. Stored
entries would remove most of the computing. At d = 11, decoder E's 108 candidate impact sites with five
ages each come to about 48 MB of Fusion Blossom entries, against roughly 4 GB of PyMatching matchers. That
figure is worked out from the entry sizes above, not measured.

## Reproduce

From the repository root, on Python 3.11 or later:

```bash
pip install -e ".[fusion]"
pip install -r benchmarks/fusion_blossom/requirements.txt   # the versions behind results/
python benchmarks/fusion_blossom/compare.py                 # about 10 min
python benchmarks/fusion_blossom/significance.py            # about 3 min
python benchmarks/fusion_blossom/significance.py --distances --ext-distances 11 --ext-bursts 256 \
    --ext-shots 4000 --seed 8 --out benchmarks/fusion_blossom/results/significance_d11.json
python benchmarks/fusion_blossom/cache.py                   # about 3 min
```

Failure counts are seeded and reproduce exactly with the pinned versions; timings depend on the machine.
`compare.py` covers accuracy and speed, `significance.py` the bootstrap intervals and `cache.py` the stored
entries, with shared setup in `common.py`. Outputs go to `results/`, each with its package versions and
arguments, and `results/SHA256SUMS` has their checksums.
