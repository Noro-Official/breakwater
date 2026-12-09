# Design

The living design document is the Claude Doc "FABLE-Inspect: Design Doc"
(https://claude.ai/artifact/F2XBqWyU46U7FVQfEiz1Ro), which covers objectives, the evidence ledger,
core abstractions, engines, correctness, performance, interfaces, related work and milestones.
The software has since been named Breakwater; FABLE remains the name of its decision method.

## Decisions recorded in code so far

- The impact event is the statistical unit. A contrast refuses to run unless both arms cover every event.
- Raw counts (shots, all-correct shots) are stored, not only per-event rates.
- Decoders must be registered with an information set. Oracle results are never deployable.
- Every `Contrast` names the uncertainty it covers (`monte_carlo_under_frozen_model`).
- Stored-data checks verify the analysis layer only. They are kept separate from regeneration tests,
  which rerun the simulator.
- The PACER archive is read from its own repository and verified against its checksums, never copied.
- Tasks keep full four-bin outcome histograms, so any endpoint (any output, either observable) is available.
- `FC_comp` (correlated matching on the complemented, clipped realised-event DEM) is registered as an oracle.
- Effects record every decoder they draw on; an oracle-minus-background effect is an observed decoder
  improvement, not an information ceiling.
- Matched-count results report the share of bootstrap replicates truncated at the sweep's edges.
- Within-event binomial resampling is the default for new analyses; `within_event="none"` reproduces the
  archived intervals exactly. Layout arms are resampled independently because measured coupling is nil.
- Robustness verdicts use map-wide simultaneous intervals; nominal verdicts are reported alongside.
- M1 gate revised: the five-round reversal was to be recovered as a frontier; the confirmatory study showed it
  does not replicate, so the gate is met by recording that result in the map instead.
- The headroom check blocks only on a bound for the campaign's own model; without one it reports `unknown`.
- M3's second operation is the simulator's own three-patch chain (`pacer_chain_surgery`, two sequential ZZ
  merges) rather than a new circuit: it already passed structural checks, it runs through the same pipeline
  as the CNOT, and the typed band was defined on the CNOT and never tuned on it. A factory stage waits for a
  chosen schedule.
- Every layout in M3 and M4 has the memory rule's budget; typed and shallow move weak sites out of their band
  to the memory rule's next donors, so per-type budgets are identical by construction.
- M3 and both M4 forms were frozen before any trajectory existed. M3's endpoint text was corrected once,
  before any data, to the worse-basis excess risk the code computes (recorded in the protocol).
- M4's form is chosen by M3's decision, and the runner refuses the other form.
- The fabricate-once programs all merge both interfaces once, because the chain's X-basis observable is only
  defined for such sequences; they vary order and timing instead.
- Decoder-against-decoder contrasts resample each event's shots once for both decoders when a joint outcome
  table exists (`decoder_contrast`, within_event="paired"). On the d = 13 population study this changes
  interval widths by under 1% because between-event variation dominates; it matters when shots per event
  are few.
- Every frozen-protocol analysis goes through `protocol_analysis.compare` and `decide`; the archived d = 9
  confirmatory result is reproduced exactly from its shards in CI.
- The decision report derives its recommendation from fixed rules over stored results and stays
  provisional while any milestone it depends on is pending.
