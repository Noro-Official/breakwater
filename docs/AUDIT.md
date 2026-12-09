# Audit status (BW-001 to BW-022)

Fixed on branch `audit-fixes`. Stim-dependent tests must pass before this merges (see the last section).

| ID | Area | Fix |
|---|---|---|
| BW-001 | CI | Not a code defect: GitHub Actions is blocked by account billing. Tests run locally until that is resolved. |
| BW-002, BW-005, BW-011, BW-012 | `open_model/benchmark.py` | Scores are unresolved when the denominator's interval reaches zero, with no clamping. `validate` recomputes every score from the stored arms and checks events, budget, layout hash and protectable sites. The leaderboard ranks recomputed scores only and reports how many are resolved. F is a reference, not an upper bound (BENCHMARK.md). |
| BW-003, BW-004, BW-006, BW-007 | `stim_burst.py`, `burst_reweight.py` | Burst parameters are validated. Overlapping channels compose exactly (XOR for flips, products of depolarising contractions). Circuits without coordinates, or with MPP/MXX/MYY/MZZ measurements, are refused rather than silently mis-modelled. |
| BW-008 | `information.py` | `deployable` still means "uses no oracle information". A new `deployment` (SIMULATION_ONLY, END_OF_SHOT, STREAMING) and `requirements` describe what running it needs: a witness decoder needs a sensor whose record arrives before the decoding deadline, and E needs a design-time template plus the whole shot's syndrome. Latency is not measured. |
| BW-009 | `report.py` | Every recommendation is labelled as a simulation result. The fabrication case says to validate PACER's physics first. Each report includes a validation-status line. |
| BW-010 | `hal_rise/layout.py` | Layouts reject empty checks, duplicate or non-finite positions, out-of-range or repeated JSON indices, and non-positive pitch or cell size. |
| BW-015 | `burst_decode.py` | Reweighted matchers live in a bounded LRU cache (`cache_size`, default 256). |

BW-013, BW-014 and BW-016 to BW-022 are open.

## Verifying this branch

From a checkout with stim and pymatching installed:

    git fetch origin audit-fixes && git checkout audit-fixes
    python -m pytest -q

Expect no failures. In the cloud container these 21 tests skip because stim is missing.
