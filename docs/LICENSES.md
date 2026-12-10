# Licences of everything Breakwater uses

Checked 2026-11-24, before the repository is made public.

| component | how Breakwater uses it | licence |
|---|---|---|
| Breakwater | this repository | MIT (Eric Kim) |
| numpy | required dependency | BSD-3-Clause |
| pytest, networkx | test dependencies | MIT, BSD-3-Clause |
| PACER reproducibility package (`lattice-surgery-burst-protection`) | read in place, never copied; `verify` and the robustness map | code MIT, data CC BY 4.0 (Eric Kim) |
| PACER simulator (`waveguide-please`, private) | pinned at a commit for regeneration and new campaigns; not vendored | MIT (Eric Kim); repository private |
| Hold-the-merge study results (`src/breakwater_qec/hold/data/`) | nine published files copied byte for byte from `lattice-surgery-burst-protection/pacer_timing_2026-12` and hash-checked on load (`breakwater hold reproduce`) | MIT/CC BY 4.0 (Eric Kim); public since 10 Dec 2026 |
| Released PACER simulator (`lattice-surgery-burst-protection/pacer_simulator`, public since 10 Dec 2026) | run in place by `breakwater hold rerun`; not vendored | MIT (Eric Kim) |
| Stim, PyMatching, SciPy | needed only to run the simulator | Apache-2.0, Apache-2.0, BSD-3-Clause |
| EQuS HAL | optional, pinned, never vendored; only `hal_rise/hal_adapter.py` imports it | MIT (MIT EQuS); attribution kept in HAL-RISE docs |

## Material copied into this repository from private sources

These are Eric Kim's own material, so licensing is not the question; whether to publish them is.

- `research/regeneration/fixtures/stage13_information_diagnostic/`: arrays copied unchanged (subsets) from the
  stage-13 witness results in the PACER evidence archive. Provenance and original hashes in
  `PROVENANCE.json`.
- `research/regeneration/fixtures/cnot_layout/`: stabilizer tables and typed depths exported from the private
  simulator's `cnot_layout`, used to check Breakwater's own annotation.
- `research/regeneration/frozen_readout_tables/`: readout lookup tables frozen by the d = 13 decoder-validity study.
- `src/breakwater_qec/regenerate.py` records SHA-256 digests of private simulator inputs (no content).

Before going public, decide whether each of these may be released, and whether the PACER simulator itself
will be. Breakwater's `verify`, robustness map, report, exposure maps and HAL-RISE run without the private
simulator; regeneration and new campaigns do not.
