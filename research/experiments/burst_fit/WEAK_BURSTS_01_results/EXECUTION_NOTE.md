# WEAK_BURSTS_01 execution note

- Registered at `f867723`; protocol SHA-256 `13b4cbfde5b219715940f9fee1250131d2d9bfb95167a5b594e095a502eff86f`.
- Run on 2026-12-11, 10:30 to 12:48 (UTC+8), from `main` at `adc1ac4`. The commits after `f867723` do not touch the protocol, the script or the search code.
- Windows, Python 3.12, NumPy 2.5.5, SciPy 1.18.1, Stim 1.16.0, Numba 0.68.1; 20 workers.
- 1032 of 1032 jobs finished without errors. `passes.zip` holds their outputs.
- `result.md` and `result.json` are exactly as `analyze` wrote them.

## Notes made after seeing the result (not part of the protocol)

- The combined null is exactly 0 in every band, so the printed p = 0 overstates the evidence. Taking a null of 1 (a rough 95% upper bound for zero counts in three shift replicas), the z = 4.5 band stays significant (6 events, p about 6e-4) and the 5.5 and 5.0 bands do not (3 events, p about 0.08).
- 16 broad events have peak z >= 6.06, against 10 events reported on 25 November. This protocol requires persistence only above 4.5; November required it above 6.06. `posthoc_persist_check.py` reruns 11 experiments with persistence at 6.06: the 10 additional events (broad and narrow) disappear, and X/sample_39 returns its November score (6.44). Run it from the repository root with the archive folder as its argument.
- Q2 test (a) assumes equal X and Z efficiency at 6.06. At p_depol 0.3 the injection measured 0.70 (X) and 0.45 (Z), from 20 injections each.
