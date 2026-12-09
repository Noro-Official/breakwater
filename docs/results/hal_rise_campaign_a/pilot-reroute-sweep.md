# HAL-RISE layout sweep

Static burst exposure of EQuS HAL layouts (HAL-RISE, a Breakwater subproject). Burst model: every
qubit within the radius is hit and hit data qubits are erased; positions scaled to PACER's 1.15 mm
nearest-neighbour pitch. Uncorrectable area is the chip area where an impact erases the support of
a logical operator, so that no decoder can recover even knowing the footprint. Estimated on a deterministic impact grid;
not a logical error rate.

| layout | code | HAL layout | hardware complexity | tiers | radius (pitches) | uncorrectable area (mm^2) | X / Z | hit area (mm^2) | mean data hit | max data hit | Tanner components |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| surface_d4 | surface_d4 | native |  |  | 1 | 0.0 | 0.0 / 0.0 | 57.0 | 1.17 | 2 | 1.02 |
| surface_d4 | surface_d4 | native |  |  | 2 | 0.0 | 0.0 / 0.0 | 96.9 | 2.73 | 7 | 1.06 |
| surface_d4 | surface_d4 | native |  |  | 3 | 28.8 | 16.4 / 16.4 | 143.2 | 4.18 | 14 | 1.09 |
| surface_d4 | surface_d4 | native |  |  | 4 | 70.8 | 44.6 / 44.6 | 197.5 | 5.38 | 16 | 1.10 |
| 24__4__4___circular_s0 | [[24, 4, 4]] | circular | 1.758 | 5 | 1 | 0.0 | 0.0 / 0.0 | 144.2 | 0.64 | 3 | 1.16 |
| 24__4__4___circular_s0 | [[24, 4, 4]] | circular | 1.758 | 5 | 2 | 0.0 | 0.0 / 0.0 | 244.2 | 1.58 | 5 | 1.26 |
| 24__4__4___circular_s0 | [[24, 4, 4]] | circular | 1.758 | 5 | 3 | 5.3 | 5.3 / 5.3 | 321.7 | 2.71 | 10 | 1.12 |
| 24__4__4___circular_s0 | [[24, 4, 4]] | circular | 1.758 | 5 | 4 | 46.0 | 46.0 / 46.0 | 407.7 | 3.87 | 15 | 1.11 |
| 24__4__4___circular_s0_refined | [[24, 4, 4]] | circular | 1.764 | 5 | 1 | 0.0 | 0.0 / 0.0 | 144.2 | 0.64 | 3 | 1.12 |
| 24__4__4___circular_s0_refined | [[24, 4, 4]] | circular | 1.764 | 5 | 2 | 0.0 | 0.0 / 0.0 | 244.2 | 1.58 | 5 | 1.56 |
| 24__4__4___circular_s0_refined | [[24, 4, 4]] | circular | 1.764 | 5 | 3 | 0.1 | 0.1 / 0.1 | 321.7 | 2.71 | 10 | 1.46 |
| 24__4__4___circular_s0_refined | [[24, 4, 4]] | circular | 1.764 | 5 | 4 | 35.9 | 35.9 / 35.9 | 407.7 | 3.87 | 15 | 1.27 |
| 24__4__4___community_s0 | [[24, 4, 4]] | community | 1.957 | 6 | 1 | 0.0 | 0.0 / 0.0 | 121.2 | 0.78 | 3 | 1.18 |
| 24__4__4___community_s0 | [[24, 4, 4]] | community | 1.957 | 6 | 2 | 0.4 | 0.4 / 0.4 | 205.2 | 1.88 | 6 | 1.16 |
| 24__4__4___community_s0 | [[24, 4, 4]] | community | 1.957 | 6 | 3 | 24.2 | 24.2 / 24.2 | 287.0 | 3.03 | 10 | 1.15 |
| 24__4__4___community_s0 | [[24, 4, 4]] | community | 1.957 | 6 | 4 | 79.3 | 79.3 / 79.3 | 376.8 | 4.19 | 13 | 1.14 |
| 24__4__4___community_s0_refined | [[24, 4, 4]] | community | 1.813 | 5 | 1 | 0.0 | 0.0 / 0.0 | 121.2 | 0.78 | 3 | 1.32 |
| 24__4__4___community_s0_refined | [[24, 4, 4]] | community | 1.813 | 5 | 2 | 0.0 | 0.0 / 0.0 | 205.2 | 1.88 | 6 | 1.55 |
| 24__4__4___community_s0_refined | [[24, 4, 4]] | community | 1.813 | 5 | 3 | 0.1 | 0.1 / 0.1 | 287.0 | 3.03 | 10 | 1.38 |
| 24__4__4___community_s0_refined | [[24, 4, 4]] | community | 1.813 | 5 | 4 | 33.1 | 33.1 / 33.1 | 376.8 | 4.19 | 13 | 1.30 |
| 24__4__4___grid_s0 | [[24, 4, 4]] | grid | 2.120 | 7 | 1 | 0.0 | 0.0 / 0.0 | 135.4 | 0.69 | 2 | 1.14 |
| 24__4__4___grid_s0 | [[24, 4, 4]] | grid | 2.120 | 7 | 2 | 0.0 | 0.0 / 0.0 | 241.6 | 1.60 | 5 | 1.24 |
| 24__4__4___grid_s0 | [[24, 4, 4]] | grid | 2.120 | 7 | 3 | 0.5 | 0.5 / 0.5 | 327.4 | 2.66 | 9 | 1.25 |
| 24__4__4___grid_s0 | [[24, 4, 4]] | grid | 2.120 | 7 | 4 | 35.4 | 35.4 / 35.4 | 420.9 | 3.75 | 14 | 1.25 |
| 24__4__4___grid_s0_refined | [[24, 4, 4]] | grid | 1.965 | 6 | 1 | 0.0 | 0.0 / 0.0 | 135.4 | 0.69 | 2 | 1.18 |
| 24__4__4___grid_s0_refined | [[24, 4, 4]] | grid | 1.965 | 6 | 2 | 0.0 | 0.0 / 0.0 | 241.6 | 1.60 | 5 | 1.43 |
| 24__4__4___grid_s0_refined | [[24, 4, 4]] | grid | 1.965 | 6 | 3 | 0.0 | 0.0 / 0.0 | 327.4 | 2.66 | 9 | 1.44 |
| 24__4__4___grid_s0_refined | [[24, 4, 4]] | grid | 1.965 | 6 | 4 | 20.6 | 20.6 / 20.6 | 420.9 | 3.75 | 14 | 1.35 |
| 24__4__4___spectral_s0 | [[24, 4, 4]] | spectral | 1.902 | 6 | 1 | 0.0 | 0.0 / 0.0 | 135.3 | 0.69 | 3 | 1.17 |
| 24__4__4___spectral_s0 | [[24, 4, 4]] | spectral | 1.902 | 6 | 2 | 0.0 | 0.0 / 0.0 | 238.0 | 1.62 | 6 | 1.32 |
| 24__4__4___spectral_s0 | [[24, 4, 4]] | spectral | 1.902 | 6 | 3 | 6.4 | 6.4 / 6.4 | 319.5 | 2.73 | 10 | 1.26 |
| 24__4__4___spectral_s0 | [[24, 4, 4]] | spectral | 1.902 | 6 | 4 | 36.7 | 36.7 / 36.7 | 410.4 | 3.84 | 13 | 1.26 |
| 24__4__4___spectral_s0_refined | [[24, 4, 4]] | spectral | 1.880 | 6 | 1 | 0.0 | 0.0 / 0.0 | 135.3 | 0.69 | 3 | 1.21 |
| 24__4__4___spectral_s0_refined | [[24, 4, 4]] | spectral | 1.880 | 6 | 2 | 0.0 | 0.0 / 0.0 | 238.0 | 1.62 | 6 | 1.49 |
| 24__4__4___spectral_s0_refined | [[24, 4, 4]] | spectral | 1.880 | 6 | 3 | 4.7 | 4.7 / 4.7 | 319.5 | 2.73 | 10 | 1.40 |
| 24__4__4___spectral_s0_refined | [[24, 4, 4]] | spectral | 1.880 | 6 | 4 | 25.3 | 25.3 / 25.3 | 410.4 | 3.84 | 13 | 1.34 |
| 24__4__4___spring_s0 | [[24, 4, 4]] | spring | 1.972 | 6 | 1 | 0.0 | 0.0 / 0.0 | 112.0 | 0.83 | 3 | 1.15 |
| 24__4__4___spring_s0 | [[24, 4, 4]] | spring | 1.972 | 6 | 2 | 0.0 | 0.0 / 0.0 | 196.4 | 1.97 | 7 | 1.22 |
| 24__4__4___spring_s0 | [[24, 4, 4]] | spring | 1.972 | 6 | 3 | 1.6 | 1.6 / 1.6 | 280.5 | 3.11 | 8 | 1.25 |
| 24__4__4___spring_s0 | [[24, 4, 4]] | spring | 1.972 | 6 | 4 | 43.6 | 43.6 / 43.6 | 370.1 | 4.26 | 12 | 1.25 |
| 24__4__4___spring_s0_refined | [[24, 4, 4]] | spring | 1.779 | 5 | 1 | 0.0 | 0.0 / 0.0 | 112.0 | 0.83 | 3 | 1.32 |
| 24__4__4___spring_s0_refined | [[24, 4, 4]] | spring | 1.779 | 5 | 2 | 0.0 | 0.0 / 0.0 | 196.4 | 1.97 | 7 | 1.67 |
| 24__4__4___spring_s0_refined | [[24, 4, 4]] | spring | 1.779 | 5 | 3 | 0.0 | 0.0 / 0.0 | 280.5 | 3.11 | 8 | 1.53 |
| 24__4__4___spring_s0_refined | [[24, 4, 4]] | spring | 1.779 | 5 | 4 | 16.4 | 16.4 / 16.4 | 370.1 | 4.26 | 12 | 1.39 |

## Exposure-aware selection (radius 3 pitches, complexity within 2% of the cheapest)

| code | layouts | eligible | chosen | its area (mm^2) | cheapest layout's area | median eligible area |
|---|---:|---:|---|---:|---:|---:|
| [[24, 4, 4]] | 5 | 1 | 24__4__4___circular_s0 | 5.3 | 5.3 | 5.3 |

## Exposure-aware selection (radius 4 pitches, complexity within 2% of the cheapest)

| code | layouts | eligible | chosen | its area (mm^2) | cheapest layout's area | median eligible area |
|---|---:|---:|---|---:|---:|---:|
| [[24, 4, 4]] | 5 | 1 | 24__4__4___circular_s0 | 46.0 | 46.0 | 46.0 |
