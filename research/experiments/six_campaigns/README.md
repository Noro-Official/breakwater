# Six radiation-resilience campaigns — execution package

Updated 13 Dec 2026. This package contains analyses that can run from public and local evidence, portable runners for private-data tracks, and a coverage audit. It does not claim PAEMS records were analyzed, the Breakwater Challenge was launched, or external authors reviewed results.

## Campaign status

| Campaign | Completed work in this cut | Remaining input or validation |
|---|---|---|
| A — radiation-aware layouts | Rebuilt all 20 matched qEC groups across nine codes: 60 placements and 240 static exposure profiles. At four pitches, 19 groups differ across embedding methods and 14 differ by more than 20 mm². Packaged the four closest conventional-cost pairs with a figure and reproducible script. | All exposures are pre-routing geometric screens. Circuit-level paired decoding and held-out routed layouts remain. |
| B — Fusion/Micro Blossom | Built sparse quantized tables and ran native `fusion-blossom==0.2.13` dynamic-weight decoding on 5,000 paired synthetic shots at d=3, 5, and 7. Exact 16-bit tables agreed with the 18-bit reference on all sampled predictions. Inspected Micro Blossom revision `a3530d9`; its run-time weight write path is not implemented in the current RTL. | Synthetic only. Implement a Micro Blossom weight-bank update/select path, then measure target synthesis, bandwidth, and timing. |
| C — PAEMS | Built the local mask/fitting adapter and ran a public Willow data-path dry run. It produced burst and matched-control masks without exporting syndrome bits. | PAEMS records/schema and the laboratory qubit/coupler fitter are still missing; no PAEMS-specific fit or conclusion is claimed. |
| D — Breakwater Challenge | Prepared a stratum-wise scorer and scored three dataset-shipped decoder prediction streams on one 50,000-shot public Willow profile. Breakwater already includes the separate public Mitten replay with 16,128 records and five seeded baselines, including BP+OSD-0. | The new challenge track still needs a Mitten-to-scorer adapter, a separately frozen hidden split, participant submissions, runtimes, and author-reviewed independent decoder builds. It is not launched. |
| E — resilience audit | Updated five audit questions and a coverage matrix from the new layout, decoder, and public-data results. | Proposed coverage targets remain unmet; cross-workload conclusions and scheduling-versus-protection controls remain open. |
| F — experimental data commons | Added a CC BY 4.0 Willow 105Q archive manifest and independently scanned one d=7, X-basis, 250-cycle run over HTTP byte ranges. The simple count scan found two candidate windows; the shuffled control found none. | Shot order is assumed; anomalies are not classified as impacts. The 65 GB distance-29 archive was not fetched; its record remains paper-summary-only. |

## Navigation

- [Campaign A results](campaign_A/README.md)
- [Campaign B results](campaign_B/README.md)
- [Campaign C runner and Willow dry run](campaign_C/README.md)
- [Campaign D scorer and public reference example](campaign_D/challenge_protocol.md)
- [Campaign E audit](campaign_E/README.md)
- [Campaign F Willow commons](campaign_F/README.md)

The public Willow scan used the archive in [Zenodo record 13273331](https://zenodo.org/records/13273331), licensed CC BY 4.0. The 2026 paper describing the wider scan is a preprint; its 23 distance-29 extended-event catalogue is stored separately from this one-run analysis at [arXiv:2612.09243](https://arxiv.org/abs/2612.09243).
