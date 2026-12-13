# Breakwater Challenge 2026 — ready-to-run protocol

**Question:** Can a decoder handle a radiation burst from a profile withheld during development?

## Entry format

Each released record is a QEC shot or time block with a stable `record_id`, `block_id`, code/circuit identifier, burst-profile stratum, and binary logical target. `block_id` groups correlated shots from the same event or acquisition block for uncertainty estimates. Participants return one `predicted_logical` bit string per record and `runtime_ms`. The evaluator checks equality with the true logical observable after correction. The simulator and PACER internals stay out of the participant interface.

## Tracks

1. **Accuracy:** minimize logical-record failure on public validation profiles.
2. **Efficiency:** minimize failures subject to a fixed hardware and runtime budget, reported per compatible workload stratum.
3. **Generalization:** score on profile families held out before the challenge begins. The organizer keeps this set and its labels private.

## Split and reporting rules

- Group related shots and burst events before splitting; no event or neighboring time block may cross from train to test.
- Freeze the public and hidden split manifests, baseline outputs, scoring code, and a hash of the hidden archive before accepting submissions.
- Report each `profile_id × workload × split` stratum separately with sample count, failures, cluster-bootstrap 95% interval, median and 95th-percentile runtime. The scorer also emits a Wilson interval for an independent-record diagnostic; correlated records must be interpreted using the block bootstrap. Do not rank incompatible circuits in one aggregate.
- Keep three provenance labels distinct: participant-submitted, author-reviewed configuration, and organizer-run implementation.
- Only integrate external decoder code after checking its license and pinning source and configuration. Contact authors with the individual report; no one is represented as endorsing the result without review.

## Scorer

`score_predictions.py` scores organizer-held CSVs and emits JSON by split and burst profile. It deliberately emits no global winner. The repository's existing Mitten replay has its own public-record format and baseline runner; an adapter between that benchmark and this challenge scorer has not been built.

## Current status

Breakwater already contains the public [Mitten burst replay v1](../../../../docs/BYOD_BENCHMARK.md), including a 16,128-record table and five seeded decoder baselines, one of which is `ldpc` BP+OSD-0. Its [benchmark data and baseline files](../../../../benchmarks/byod/mitten_persistent_v1/) support a reproducible public comparison. That public benchmark is not a frozen hidden challenge split. This campaign has not connected Mitten predictions to the new scorer, frozen a separate hidden set, or accepted participant submissions, so the challenge is not launched.

I did use the scorer on a public reference run from the Willow 105-qubit archive: patch `d7_at_q6_7`, X basis, 250 rounds, 50,000 records. Three prediction streams shipped with the dataset scored as follows:

| Dataset decoder record | Failures | Rate | Independent-record Wilson 95% interval |
|---|---:|---:|---:|
| Correlated matching, SI1000 prior | 2,034 / 50,000 | 4.068% | 3.898–4.245% |
| Harmony, SI1000 prior | 1,982 / 50,000 | 3.964% | 3.796–4.139% |
| Libra, RL-optimized prior | 1,749 / 50,000 | 3.498% | 3.340–3.663% |

This validates the CSV adapter and stratum-wise scorer on a public dataset sample. These are decoder outputs already shipped by the dataset authors, not independent builds, participant submissions, or author-reviewed configurations. Runtime fields are absent, so the efficiency track is not scored. Cluster intervals use 1,000-shot stored-order blocks; the archive does not guarantee acquisition ordering, so interpret those intervals as provisional. Detailed scores are in `willow_public_sample_scores/`; `score_b8_sample.py` converts b8 labels and predictions into scorer inputs.
