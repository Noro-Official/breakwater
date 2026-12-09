# Benchmark results

| policy | tier / split | mean removed | cnot_central | cnot_small_footprint | cnot_large_footprint | cnot_reports_only | cnot_long_burst | cnot_phase_errors | parity3_central |
|---|---|---|---|---|---|---|---|---|---|
| builtin:typed | full / test | 0.28 | 0.29 (0.23-0.34) | 0.21 (0.08-0.35) | 0.34 (0.32-0.37) | 0.38 (0.28-0.49) | 0.35 (0.32-0.39) | 0.10 (0.08-0.12) | 0.27 (0.23-0.31) |

Each cell: fraction of the burst excess removed under decoder D0 (95% paired event-bootstrap interval).
