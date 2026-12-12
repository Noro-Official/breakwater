# Mitten burst replay v1: bring your own decoder

This benchmark runs an external decoder on a fixed, synthetic four-round
Mitten [300,60,14] memory replay. It complements, but does not enter, the
seven-scenario Breakwater open-model leaderboard. It is a comparable
decoder test, not hardware validation or a sample of field burst prevalence.

## One-minute smoke test

From the repo root, after installing Breakwater:

~~~sh
D=benchmarks/byod/mitten_persistent_v1
(cd "$D" && sha256sum -c SHA256SUMS)
breakwater bench byod-inspect "$D"
breakwater bench byod-export "$D" decoder-inputs.npz
breakwater bench byod-smoke decoder-inputs.npz smoke.npz
breakwater bench byod-score "$D" smoke.npz > smoke-report.json
breakwater bench byod-leaderboard "$D" > leaderboard.json
breakwater bench byod-leaderboard "$D" --preview > preview-leaderboard.json
~~~

The smoke adapter always predicts zero. It tests the interface and is
**not** a competitive decoder baseline. The CLI will not overwrite NPZ output files.


## Full-fixture public leaderboard

Mitten burst replay v1 bundles five independently rerun baselines. All
read the same shuffled detector-only input. The default comparison covers
all 56 bundled centers and 16,128 records per decoder: 10,752 burst and
5,376 nominal background. A method that abstains on any record is shown
with failure bounds but receives no full-fixture rank. All supplied
baseline values are on this public synthetic replay, not a hidden test.

The separate eight-event smoke comparison is frozen at NumPy 2.3.5 PCG64
seed 20261208 (events 16, 19, 20, 23, 35, 37, 45 and 50, zero-based).
It uses 2,304 records per decoder and leaves the other 13,824 records
unknown. Run it with the optional preview flag.

| Descriptive rank | Decoder | Burst block failures | Nominal background failures |
| ---: | --- | ---: | ---: |
| 1 | In-house expanded adaptive | 2,070/10,752 (19.25%) | 3/5,376 (0.06%) |
| 2 | In-house single-pulse adaptive | 2,330/10,752 (21.67%) | 1/5,376 (0.02%) |
| 3 | In-house expanded population | 2,394/10,752 (22.27%) | 1/5,376 (0.02%) |
| 4 | In-house quiet | 2,832/10,752 (26.34%) | 1/5,376 (0.02%) |
| 5 | ldpc BP+OSD-0 | 3,911/10,752 (36.37%) | 3/5,376 (0.06%) |

All 16,128 records were accepted by all five implementations. The scorer lists center-bootstrap intervals and simultaneous matched pair contrasts. These ranks order observed performance. Expanded adaptive minus In-house expanded population is −3.01 pp (simultaneous 95% interval −4.22 to −1.80); In-house single-pulse adaptive is −2.42 pp (simultaneous 95% interval −3.63 to −1.21); ldpc BP+OSD-0 is −17.12 pp (simultaneous 95% interval −18.33 to −15.91). The external comparator is the ldpc 2.2.8 library's plain minimum-sum BP+OSD-0 (maximum eight BP iterations), driven by the same nominal quiet Stim detector-error model and 600-detector matching-basis projection. It is not the full yarn telescoping decoder. These logical failure counts do not measure or certify the false-trigger rate.

**Identical input permissions.** The four in-house methods use the same
posterior-ordered elimination engine, with a fixed quiet model or a
single/expanded burst prior. All layout arms share one fixed public
newer-placement template catalogue. No decoder gets the per-shot layout,
onset, burst profile, or logical label. As a result, this tests a common
detector-only policy under layout uncertainty, **not** the matched-layout
adapted HAL result. The two architectures also differ, so outperforming
quiet BP+OSD does not alone isolate adaptation. Compare the in-house
rows to isolate the prior. This is synthetic and the seed and targets
are public; do not market this as a hidden leaderboard or hardware validation.

~~~sh
breakwater bench byod-leaderboard "$D" --submission my-decoder=predictions.npz
~~~

This is a local comparison; it never submits or publishes results. A
submission needs valid rows for the entire archive format, with optional
acceptance flags marking unattempted records as unknown. It is ranked
only on the matched selected cohort.

### Rerun the full-fixture adapters

The fixture directory contains both event-level outcome counts and the
adapter runner. The bundled source ZIP is a small, pinned public-data-only
subset of the same research implementation, solver source and yarn inputs.
It has its own SHA256SUMS. No compiled library or hidden labels are provided
to the decoder entry points.

~~~sh
S=$(mktemp -d)
unzip -q "$D/seeded_decoder_sources.zip" -d "$S"
(cd "$S" && sha256sum -c SHA256SUMS)
# Python 3.12 with Breakwater installed as above.
python -m pip install -r "$S/requirements.txt"
AD="$S/mitten_family/adaptive_osd"
c++ -O3 -std=c++17 -shared -fPIC "$AD/bp.cpp" -o "$AD/bp.so"
PYTHONPATH="$AD:$S/mitten_family/blind_burst" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python "$D/reproduce_seeded.py" "$D" --events 56 > seeded-rerun.json
breakwater bench byod-leaderboard "$D" --results seeded-rerun.json > leaderboard-rerun.json
~~~

The adapter receives only detector rows and permitted fixed model
information. Logical outcomes are accessed for scoring after the predictions for that
decoder complete. Minor solver tie or float behavior
can vary across platforms, so keep the original per-event counts when
citing the exact full-fixture or preview result.

### Run BP+OSD, BP+LSD or your own decoder

`byod-decode` runs decoder plug-ins on the replay with the same inputs as the
bundled ldpc baseline (the quiet detector error model of the nominal circuit,
projected onto the 600 matching-basis detectors) and times every decode call.
Its `bposd` plug-in with default settings reproduces the bundled
ldpc BP+OSD-0 counts. It needs `pip install "breakwater-qec[bposd]"`.

~~~sh
breakwater bench byod-decode "$D" lsd-run --jobs 4 \
  --decoder bposd=bposd \
  --decoder lsd0-fast=bplsd,max_iter=8 \
  --decoder lsd0-accurate=bplsd,max_iter=1000
breakwater bench byod-leaderboard "$D" \
  --submission lsd0-fast=lsd-run/lsd0-fast.npz \
  --submission lsd0-accurate=lsd-run/lsd0-accurate.npz > lsd-leaderboard.json
~~~

Built-ins are `bposd` (ldpc `BpOsdDecoder`) and `bplsd` (ldpc `BpLsdDecoder`,
LSD-0, one bit per growth step), both minimum-sum BP with 8 iterations unless
options after commas say otherwise: `max_iter`, `osd_order` (or `lsd_order`),
`bits_per_step`, `ms_scaling_factor`, `schedule`. Your own decoder is an import
path `package.module:attr` to a factory called as `factory(H, priors)`, which
returns an object whose `decode(syndrome)` gives an error vector (ldpc's own
convention). A correction whose syndrome does not match is counted as an
abstention, as the bundled baseline does. `--preview` or `--events N` decodes
the same seeded event cohort the leaderboard uses, and `--checkpoint DIR` saves
finished chunks so an interrupted run resumes. Each run writes one
predictions NPZ per decoder and `timing.json` with per-record decode times
by arm. Decoders are interleaved record by record in each worker, so they
share machine load evenly.

## Decode detector bits only

Give the decoder the exported arrays and, if useful, the nominal circuit
for its memory basis from the fixture directory. Do not give it raw
records, labels, scenario, onset, layout, event index, or true logical
outcomes. Export strips all those fields and applies a deterministic,
basis-specific shuffle. This prevents accidental label input, not determined
cheating: the labels are public to comparators with the full replay.
Use fresh hidden records for a genuinely blind evaluation.

The exported NPZ contains:

- X and Z: unsigned binary detector matrices [row, detector].
- dataset_id: a scalar Unicode array, binding predictions to this exact
  format and record file.
- observables: a scalar integer, giving the number of logical output bits.

Preserve row order per basis. Return a NumPy NPZ that contains:

~~~python
import numpy as np

with np.load("decoder-inputs.npz", allow_pickle=False) as inp:
    # Your function returns (logical predictions, acceptance mask).
    xp, xa = my_decode(inp["X"], basis="X")
    zp, za = my_decode(inp["Z"], basis="Z")
    np.savez_compressed(
        "predictions.npz",
        dataset_id=inp["dataset_id"],
        X_pred=xp, Z_pred=zp,
        X_accept=xa, Z_accept=za,
    )
~~~

Predictions must be binary integer or bool with shape [row, observables].
Acceptance flags, if supplied, must be binary [row]; absent flags mean all
accepted for that basis. Use acceptance zero when a decoder has not resolved
a shot. Prediction placeholders for abstentions must still be binary and
will not be scored. For a decoder with a burst trigger, optionally return
X_trigger and Z_trigger (binary [row], both required), including for
undecoded shots. The scorer reports trigger fractions but does not by
itself certify a quiet false-trigger rate.

~~~sh
breakwater bench byod-score "$D" predictions.npz > report.json
# Optional fixed-prediction comparator, aligned by the same dataset_id:
breakwater bench byod-score "$D" predictions.npz \
  --reference other-predictions.npz > paired-report.json
~~~

## What the score means

- A block failure means at least one of the recorded logical observable
  flips was predicted incorrectly.
- Accepted failures are counted over **all** records when forming the
  lower endpoint; accepting that all undecoded shots failed gives the
  upper endpoint. An accepted-only failure rate is shown separately and
  is not the benchmark's risk estimate.
- Layout differences are newer minus earlier and optional decoder
  differences are submission minus reference. Bounds permit each
  unresolved shot to be correct or wrong. All contrasts share the same
  whole-event bootstrap draws. The 95% max-deviation enclosure across
  reported contrasts adds sampling uncertainty around the identification
  bounds. It is a Monte Carlo interval for these simulated centers, not
  calibrated hardware confidence or inferred performance at other doses.
- Both layouts share some background trajectories; never treat pooled
  layout-record pairs as independent quiet trials. Neither shareable
  protocol metadata nor true error trajectories belongs in decoder input.

## Replay format and provenance

The canonical example lives in
[benchmarks/byod/mitten_persistent_v1](../benchmarks/byod/mitten_persistent_v1).
It contains 56 held-out simulated impact centers, three stress profiles,
two onset blocks, three arms, eight shots per cell and two memory bases,
for 16,128 records. The axes of each X/Z array in records.npz are
[event, profile, onset block, arm, shot, packed byte]. Bits are packed
least significant first. There are 960 detector bits followed by 60
ground-truth logical bits and four pad bits. The three arms are background
only, earlier layout, newer layout; arm names are fixed by the format.
Profile and onset labels and the number of event/shot groups are read from
the manifest and the archive shape, so compatible new suites need no
scorer changes. All bases and arms must have the same aligned event slots.

The inputs were generated from the public
[yarn](https://github.com/a7b/yarn) Mitten code, fixed hook-free extraction
order, and two publicly released placements pinned in PROVENANCE.md.
The benchmark compares complete simulated memory shots; it is not a
predeadline trigger benchmark. The raw archive's bytes, protocol, and
companion nominal circuits are identified by SHA-256. Stim sampler
versions and machines can affect regenerated streams; use the shipped
records for exact comparisons. The packet's source replay audit reproduced
all 5,376 background records and checked 48 burst records by direct Stim
fault injection.

### Additional compatible replays

Run the same commands with the path to an extracted replay instead of D.
For example, use the separate strength/background sweep replay when supplied
with the research note. Inspect first to confirm its dataset ID and profile
list, then export once; both sides of a comparison must use that exact
export and choose their permitted noise-model information in advance.
Changing or regrouping a replay produces a new dataset ID.
