# HAL-RISE seeded sweep, run 45326532716

EQuS HAL (6fa604d) placed and routed [[24,4,4]], [[42,6,6]] and [[72,8,8]] with each of its five layout
algorithms and seeds 0 to 9, 150 layouts in all, every run seeded so each layout can be regenerated (spring
seed 2 of [[24,4,4]] reproduced run 45184044366 exactly: complexity 1.748, 76.0 mm^2 at four pitches).
Exposure model and caveats as in [the first sweep](hal_rise_sweep_run45184044366.md). Raw rows:
`hal_rise_sweep_run45326532716.json`; layouts on the `results` branch under `hal_rise/run_45326532716/`.

## Spread and its relation to hardware cost

| code | radius (pitches) | complexity range | uncorrectable area min / median / max (mm^2) | layouts with zero area | rank correlation with complexity |
|---|---:|---|---|---:|---:|
| [[24, 4, 4]] | 3 | 1.75–2.12 | 0.0 / 2.6 / 24.2 | 12 of 50 | -0.20 |
| [[24, 4, 4]] | 4 | 1.75–2.12 | 11.3 / 41.7 / 79.3 | 0 of 50 | -0.26 |
| [[42, 6, 6]] | 3 | 1.97–2.40 | 0.0 / 0.6 / 5.0 | 23 of 50 | 0.69 |
| [[42, 6, 6]] | 4 | 1.97–2.40 | 0.0 / 24.5 / 51.4 | 1 of 50 | 0.49 |
| [[72, 8, 8]] | 3 | 2.28–2.80 | 0.0 / 0.0 / 0.1 | 40 of 50 | 0.20 |
| [[72, 8, 8]] | 4 | 2.28–2.80 | 0.0 / 0.0 / 8.1 | 39 of 50 | 0.19 |

## Exposure-aware selection (radius 3 pitches, complexity within 2% of the cheapest)

| code | layouts | eligible | chosen | its area (mm^2) | cheapest layout's area | median eligible area |
|---|---:|---:|---|---:|---:|---:|
| [[24, 4, 4]] | 50 | 12 | 24__4__4___spring_s5 | 4.6 | 17.3 | 5.3 |
| [[42, 6, 6]] | 50 | 5 | 42__6__6___community_s8 | 0.0 | 0.0 | 0.0 |
| [[72, 8, 8]] | 50 | 10 | 72__8__8___spectral_s0 | 0.0 | 0.0 | 0.0 |

## Exposure-aware selection (radius 4 pitches, complexity within 2% of the cheapest)

| code | layouts | eligible | chosen | its area (mm^2) | cheapest layout's area | median eligible area |
|---|---:|---:|---|---:|---:|---:|
| [[24, 4, 4]] | 50 | 12 | 24__4__4___circular_s0 | 46.0 | 76.0 | 46.0 |
| [[42, 6, 6]] | 50 | 5 | 42__6__6___spring_s1 | 0.0 | 20.6 | 20.6 |
| [[72, 8, 8]] | 50 | 10 | 72__8__8___spectral_s0 | 0.0 | 0.0 | 0.0 |

## What it shows

Choosing among layouts within 2% of the cheapest one's hardware complexity lowers the uncorrectable area at
no hardware cost in two of three codes: [[24,4,4]] at three pitches goes from 17.3 to 4.6 mm^2 and at four
pitches from 76.0 to 46.0 mm^2; [[42,6,6]] at four pitches goes from 20.6 to 0 mm^2. For [[72,8,8]] most
layouts already have zero uncorrectable area at these radii, so there is nothing to choose.

The relation between hardware cost and exposure depends on the code. For [[24,4,4]] the two are nearly
unrelated (rank correlation -0.2 to -0.3), but for [[42,6,6]] cheaper layouts also tend to be less exposed
(0.5 to 0.7). This corrects the first sweep's statement that complexity does not order layouts by
exposure: with seven layouts per code that could not be seen.

Selection is still a choice among sampled layouts. Putting exposure into HAL's own objective could do
better and is the natural next step; whether lower static exposure means lower logical risk still needs
circuit-level simulation of chosen and rejected layouts.
