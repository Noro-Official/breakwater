# HAL-RISE layout sweep, run 45184044366

EQuS HAL at commit 6fa604d placed and routed five codes under each of its layout options, with three seeds
for spring. Breakwater computed the static burst exposure of every layout (model in
[docs/projects/HAL_RISE.md](../projects/HAL_RISE.md)): positions scaled to PACER's 1.15 mm qubit pitch,
every qubit within the burst radius hit, hit data qubits erased. Uncorrectable area is the chip area in
mm^2 where an impact erases the support of a logical operator. Each value is exact for its layout and
the model; nothing here is a logical error rate. Raw rows for all radii, hit areas and native surface-code
references: `hal_rise_sweep_run45184044366.json`. Exported layouts: `results` branch, `hal_rise/run_45184044366/`.

## Uncorrectable area by layout (mm^2)

### radial code (r = 2, s = 2), [[16, 2, 4]]

| HAL layout | hardware complexity | tiers | 2 pitches | 3 pitches | 4 pitches |
|---|---:|---:|---:|---:|---:|
| spectral | 1.46 | 2 | 5.1 | 31.9 | 64.1 |
| spring (seed 1) | 1.50 | 3 | 0.0 | 0.2 | 23.9 |
| spring (seed 2) | 1.51 | 3 | 0.0 | 1.7 | 36.6 |
| grid | 1.56 | 3 | 0.0 | 1.6 | 37.6 |
| spring (seed 0) | 1.56 | 3 | 1.1 | 29.3 | 69.1 |
| community | 1.64 | 3 | 0.2 | 31.8 | 74.6 |
| circular | 1.69 | 4 | 3.6 | 41.0 | 79.7 |

### [[24, 4, 4]]

| HAL layout | hardware complexity | tiers | 2 pitches | 3 pitches | 4 pitches |
|---|---:|---:|---:|---:|---:|
| spring (seed 2) | 1.75 | 5 | 0.1 | 17.3 | 76.0 |
| circular | 1.76 | 5 | 0.0 | 5.3 | 46.0 |
| spectral | 1.79 | 5 | 0.0 | 0.0 | 13.3 |
| community | 1.85 | 5 | 0.0 | 2.1 | 38.4 |
| spring (seed 1) | 1.89 | 5 | 0.0 | 4.7 | 43.8 |
| spring (seed 0) | 1.97 | 6 | 0.0 | 1.6 | 43.6 |
| grid | 2.12 | 7 | 0.0 | 0.5 | 35.4 |

### [[42, 6, 6]]

| HAL layout | hardware complexity | tiers | 2 pitches | 3 pitches | 4 pitches |
|---|---:|---:|---:|---:|---:|
| spring (seed 1) | 1.99 | 6 | 0.0 | 0.0 | 0.0 |
| spring (seed 2) | 1.99 | 6 | 0.0 | 0.0 | 24.1 |
| spring (seed 0) | 2.01 | 6 | 0.0 | 0.0 | 17.2 |
| community | 2.05 | 6 | 0.0 | 0.0 | 4.5 |
| grid | 2.19 | 8 | 0.0 | 0.0 | 3.6 |
| spectral | 2.30 | 8 | 0.0 | 1.3 | 27.2 |
| circular | 2.31 | 8 | 0.0 | 3.7 | 26.1 |

### [[72, 8, 8]]

| HAL layout | hardware complexity | tiers | 2 pitches | 3 pitches | 4 pitches |
|---|---:|---:|---:|---:|---:|
| spectral | 2.28 | 8 | 0.0 | 0.0 | 0.0 |
| spring (seed 0) | 2.45 | 9 | 0.0 | 0.0 | 0.0 |
| grid | 2.56 | 10 | 0.0 | 0.0 | 0.0 |
| community | 2.63 | 11 | 0.0 | 0.0 | 0.0 |
| spring (seed 2) | 2.65 | 11 | 0.0 | 0.0 | 0.0 |
| spring (seed 1) | 2.66 | 11 | 0.0 | 0.0 | 0.0 |
| circular | 2.69 | 11 | 0.0 | 0.1 | 8.1 |

### [[144, 12, 12]]

| HAL layout | hardware complexity | tiers | 2 pitches | 3 pitches | 4 pitches |
|---|---:|---:|---:|---:|---:|
| grid | 2.69 | 10 | 0.0 | 0.0 | 0.0 |
| spectral | 2.71 | 11 | 0.0 | 0.0 | 0.0 |
| spring (seed 2) | 2.83 | 12 | 0.0 | 0.0 | 0.0 |
| spring (seed 0) | 3.04 | 13 | 0.0 | 0.0 | 0.0 |
| spring (seed 1) | 3.05 | 13 | 0.0 | 0.0 | 0.0 |
| circular | 3.37 | 16 | 0.0 | 0.0 | 0.0 |
| community | 3.44 | 15 | 0.0 | 0.0 | 0.0 |

## What it shows

Correction (seeded sweep, run 45326532716, 50 layouts per code): hardware complexity and exposure are
nearly unrelated for [[24,4,4]] but moderately related for [[42,6,6]] (rank correlation 0.5 to 0.7), so
the sentence below about complexity not ordering layouts holds for [[24,4,4]] only. See
[the seeded sweep](hal_rise_sweep_run45326532716.md).

Layouts with almost the same hardware cost can differ several-fold in burst exposure. For [[24,4,4]] at
a four-pitch radius, spring seed 2 (complexity 1.75), circular (1.76) and spectral (1.79) leave 76, 46
and 13 mm^2 uncorrectable. For [[42,6,6]] at four pitches, two spring seeds of equal complexity (1.99)
give 0 and 24 mm^2.

The spread between seeds of one algorithm is as large as the spread between algorithms, and hardware
complexity does not order the layouts by exposure. So exposure is not something HAL's current options
control. Selecting among candidate layouts of equal cost, or adding exposure to HAL's objective, could
lower it at no hardware cost. That is the case for an exposure metric next to `benchmark()`.

The screen only bites once a burst covers about d data qubits. For [[72,8,8]] and [[144,12,12]] every
layout has zero uncorrectable area up to four pitches, apart from one [[72,8,8]] circular layout with
8 mm^2. Their differences will show up in hit counts and Tanner-graph spread, or under circuit-level
noise, not in this erasure test at these radii.

## Checks and caveats

- Scaling. Every HAL layout of the generalized toric codes has the same median nearest-neighbour
  spacing (two grid cells), so a fixed physical size per cell gives identical numbers. The radial code's
  layouts differ in spacing; with a fixed cell size its 3-pitch spread narrows from 0 to 41 mm^2 to
  18 to 41 mm^2, so part of its spread comes from the equal-pitch rule.
- One layout per algorithm and seed. HAL varies from run to run unless its global random number
  generators are seeded. This run seeded them only for spring; the community layout of [[24,4,4]]
  scored complexity 1.847 here and 1.980 in an earlier run. The export script now seeds every run.
- Codes with different k are not comparable through these areas. The native surface codes in the JSON
  are geometry references, not competitors: one logical qubit against four to twelve.
- The erasure model ignores partial hits, timing, check-qubit faults and background noise.
