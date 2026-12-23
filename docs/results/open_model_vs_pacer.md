# Open model against PACER

Excess-risk difference, comparator minus typed, in units of 10⁻³ per operation, with 95% intervals.
Positive means typed is lower. Only the direction is compared; see `model_comparison.py` for why.

> **The open-model CNOT column predates a fix.** These runs used an open-model CNOT with a detector bug
> (fixed in PR #19) that added false burst-free failures under matching. The `cnot_*` rows need a rerun
> with the `open-model` workflow before their size or direction is relied on. PACER's values are unaffected.

| configuration | comparison | open model | PACER | PACER source | verdict |
|---|---|---|---|---|---|
| cnot_d5_central | shallow vs typed, D0 | +1.37 (-0.05 to +2.56) | +0.38 (+0.17 to +0.87) | map footprint = 1 | same direction, one unresolved |
| cnot_d5_central | shallow vs typed, F (oracle) | +0.22 (-0.82 to +1.34) | +0.22 (+0.04 to +0.51) | map footprint = 1 | same direction, one unresolved |
| cnot_d5_central | universal vs typed, D0 | -4.15 (-5.85 to -2.93) | -0.34 (-0.53 to -0.14) | map footprint = 1 | agree |
| cnot_d7_central | shallow vs typed, D0 | -0.15 (-1.53 to +1.40) | +0.42 (+0.29 to +0.57) | map distance = 9 | opposite point, one unresolved |
| cnot_d7_central | shallow vs typed, F (oracle) | +0.36 (-1.16 to +1.82) | +0.17 (+0.12 to +0.27) | map distance = 9 | same direction, one unresolved |
| cnot_d7_central | universal vs typed, D0 | -1.48 (-2.83 to +0.01) | – | map distance = 9 | no PACER value |
| cnot_d5_short_footprint | shallow vs typed, D0 | -0.24 (-1.27 to +0.69) | +1.35 (+0.56 to +2.30) | map footprint = 0.7 | opposite point, one unresolved |
| cnot_d5_short_footprint | shallow vs typed, F (oracle) | -0.21 (-1.16 to +0.68) | +0.76 (+0.31 to +1.31) | map footprint = 0.7 | opposite point, one unresolved |
| cnot_d5_short_footprint | universal vs typed, D0 | -0.60 (-2.12 to +0.26) | -0.39 (-0.56 to -0.21) | map footprint = 0.7 | same direction, one unresolved |
| cnot_d5_long_footprint | shallow vs typed, D0 | +4.39 (+2.23 to +7.62) | +0.02 (-0.17 to +0.22) | map footprint = 2 | same direction, one unresolved |
| cnot_d5_long_footprint | shallow vs typed, F (oracle) | +2.37 (+0.48 to +3.88) | +0.04 (-0.15 to +0.23) | map footprint = 2 | same direction, one unresolved |
| cnot_d5_long_footprint | universal vs typed, D0 | -19.98 (-24.27 to -17.26) | -0.35 (-0.54 to -0.16) | map footprint = 2 | agree |
| cnot_d5_no_reports | shallow vs typed, D0 | +0.29 (-0.91 to +1.39) | +0.13 (-0.06 to +0.33) | map report_scale = 0 | unresolved in both |
| cnot_d5_no_reports | shallow vs typed, F (oracle) | +0.23 (-0.88 to +1.30) | +0.10 (-0.09 to +0.29) | map report_scale = 0 | unresolved in both |
| cnot_d5_no_reports | universal vs typed, D0 | -1.29 (-2.40 to -0.25) | -0.20 (-0.39 to -0.02) | map report_scale = 0 | agree |
| cnot_d5_short_burst | shallow vs typed, D0 | +0.22 (-0.79 to +1.20) | +0.06 (-0.10 to +0.23) | map duration_cap = 10 | unresolved in both |
| cnot_d5_short_burst | shallow vs typed, F (oracle) | +0.17 (-0.83 to +1.02) | +0.03 (-0.13 to +0.17) | map duration_cap = 10 | unresolved in both |
| cnot_d5_short_burst | universal vs typed, D0 | -1.72 (-2.69 to -0.65) | -0.15 (-0.29 to +0.04) | map duration_cap = 10 | same direction, one unresolved |
| parity3_d5_central | shallow vs typed, D0 | +8.54 (+6.56 to +10.59) | +1.51 (+1.14 to +1.96) | M3 result | agree |
| parity3_d5_central | shallow vs typed, F (oracle) | +1.97 (+0.82 to +3.17) | +0.87 (+0.64 to +1.13) | M3 result | agree |
| parity3_d5_central | universal vs typed, D0 | -2.10 (-3.33 to -0.88) | – | M3 result | no PACER value |

Verdicts: agree 5, no PACER value 2, opposite point, one unresolved 3, same direction, one unresolved 7, unresolved in both 4.

## Pairings

| configuration | PACER counterpart | why it is approximate |
|---|---|---|
| cnot_d5_central | footprint = 1 | central burst against PACER's nominal cell (d = 9) |
| cnot_d7_central | distance = 9 | the nearest distance both models cover (open d = 7, PACER d = 9) |
| cnot_d5_short_footprint | footprint = 0.7 | half the central footprint against PACER's 0.7x |
| cnot_d5_long_footprint | footprint = 2 | twice the central footprint against PACER's 2x |
| cnot_d5_no_reports | report_scale = 0 | no report errors in either model |
| cnot_d5_short_burst | duration_cap = 10 | a burst cut at 10 rounds in both |
| parity3_d5_central | M3 (three-patch chain) | three-patch parity measurement against PACER's three-patch chain (M3, d = 9) |

Configurations without a PACER counterpart: cnot_d5_report_only (PACER has no report-only burst); cnot_d5_long_burst (PACER varies the cap on duration, not the decay time); cnot_d5_phase_errors (PACER's model has no correlated phase errors); cnot_d5_phase_only (PACER's model has no correlated phase errors).
