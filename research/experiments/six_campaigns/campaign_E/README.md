# Radiation resilience audit — evidence cut

This is a reproducible evidence inventory, not the full public audit proposed in the campaign brief. It now combines the existing HAL-RISE, PACER/Stim, and M3/M4 results with a 20-group qEC static exposure screen, Fusion Blossom synthetic decoding comparisons, a Willow raw-data sample scan, and public decoder-prediction scoring. Results remain separated by their evidence type and provenance.

## Key findings

- **Layouts:** At four pitches, 19 of 20 matched qEC groups differ across spectral/MDS/spring static exposure, and 14 have a spread above 20 mm². The tightest-cost `rad3_3` pair has a 0.286% HAL complexity spread and 49.26 mm² exposure spread. This is a pre-routing geometric result.
- **Weight tables:** On one generated d=5 burst profile, event-informed Fusion Blossom decoding reduced failures from 4.08% to 3.18% across 5,000 paired shots. An exact 16-bit table matched the 18-bit predictions. d=3/d=7 intervals include zero; the synthetic result is not experimental or hardware evidence. Source inspection at the pinned Micro Blossom revision found that run-time edge-weight writes are not implemented, so no RTL cost or throughput claim is available.
- **Willow:** A single 50,000-shot d=7 X-basis run yielded two count-anomaly candidates and no shuffled-control candidates. The public archive does not guarantee shot order, and the scan does not identify radiation causality.
- **Challenge:** The scorer has been exercised on three dataset-shipped Willow prediction streams. Breakwater already ships a public 16,128-record Mitten replay with five seeded baselines, including BP+OSD-0; a separate hidden split, participant submissions, and author-reviewed independent configurations remain absent, so the new challenge track has not launched.
- **PAEMS:** The local mask runner completed on a Willow public-stream dry run. PAEMS-specific records, schema, and qubit/coupler fitter are still missing.

## Navigation

- [Five audit questions and evidence boundaries](audit_questions.md)
- [Coverage matrix](audit_coverage.csv)
- [Campaign A: 20 matched qEC groups](../campaign_A/README.md)
- [Campaign B: Fusion Blossom results](../campaign_B/README.md)
- [Campaign C: PAEMS mask runner](../campaign_C/README.md)
- [Campaign D: challenge scorer example](../campaign_D/challenge_protocol.md)
- [Campaign F: Willow commons sample](../campaign_F/README.md)

The audit does not declare an overall decoder, code, or layout winner across incompatible workloads and evidence categories.
