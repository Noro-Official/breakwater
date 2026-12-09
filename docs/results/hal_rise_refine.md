# HAL-RISE refinement after re-routing in HAL

Each refined placement was written back into HAL, routed by HAL and kept only if HAL left the
positions unchanged. Hardware complexity is HAL's own figure for the routed layout.

| code | refined | positions kept | mean area before → after (mm², 4 pitches) | median complexity change | worse complexity |
|---|---|---|---|---|---|
| 2444 | 50 | 50 | 44.8 → 23.0 | -0.064 | 21 of 50 |
| 4266 | 50 | 50 | 22.2 → 10.0 | -0.063 | 2 of 50 |
| 7288 | 50 | 50 | 1.6 → 0.0 | -0.056 | 5 of 50 |

## Selection with refined layouts in the pool (4 pitches, within 2% of the cheapest)

| code | pool | chosen | complexity | uncorrectable (mm²) |
|---|---|---|---|---|
| [[24, 4, 4]] | HAL only | 24__4__4___circular_s0 | 1.758 | 46.0 |
| [[24, 4, 4]] | HAL + refined | 24__4__4___spring_s5_refined | 1.637 | 33.6 |
| [[42, 6, 6]] | HAL only | 42__6__6___spring_s1 | 1.988 | 0.0 |
| [[42, 6, 6]] | HAL + refined | 42__6__6___spring_s9_refined | 1.948 | 0.0 |
| [[72, 8, 8]] | HAL only | 72__8__8___community_s3 | 2.432 | 0.0 |
| [[72, 8, 8]] | HAL + refined | 72__8__8___spectral_s0_refined | 2.348 | 0.0 |
