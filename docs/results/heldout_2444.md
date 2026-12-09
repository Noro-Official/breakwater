# HAL-RISE fixed-budget benchmark for [[24,4,4]]

The held-out cohort used seeds 10–39 across five HAL layout algorithms. HAL generated 150 originals
and successfully rerouted all 150 refinements while preserving their refined positions. Every
export had a valid HAL complexity score. Each pool contained 63 distinct labelled geometries, so
the 30 seed blocks describe this benchmark and do not represent 30 independent physical designs.

## Four-pitch static erasure result

The pooled 2% cap was 1.792959, relative to the cheapest routed original with HAL complexity
1.757803. Areas below use a shared impact grid at four steps per pitch.

| Pooled decision | Layout | HAL complexity | Static uncorrectable area |
| --- | --- | ---: | ---: |
| Cheapest original | Circular, seed 10 | 1.758 | 45.96 mm² |
| Best eligible original | Circular, seed 10 | 1.758 | 45.96 mm² |
| Best eligible rerouted refinement | Community, seed 38 | 1.776 | 0.74 mm² |

The refined layout lowered pooled static uncorrectable area by 98.4% at 1.0% higher HAL
complexity than the cheapest original. The seed-38 parent had complexity 1.936 and area
20.66 mm² before refinement and fell outside the pooled cap. Refinement brought it inside the cap
while lowering its area. At eight grid steps per pitch, the same layouts won and the pooled
areas were 46.60 and 0.93 mm², respectively.

Using each seed's own cheapest original to set its cap, adding refinements improved the best
eligible layout in 30 of 30 seed blocks at both grid resolutions. The median additional reduction
at four steps per pitch was 17.77 mm², with a range of 9.92–45.21 mm². The median at eight steps
per pitch was 17.64 mm². Original-only selection at 2% chose the cheapest original in every block
by exposure score. The result is descriptive evidence for this code and static circular known-erasure
model. The subsequent [circuit-level validation](circuit_2444.md) tested one held-out layout pair.

| Pooled budget above cheapest original | Eligible originals | Eligible refinements | Best original area | Best refinement area |
| --- | ---: | ---: | ---: | ---: |
| 0% | 30 | 12 | 45.96 mm² | 2.23 mm² |
| 2% | 35 | 59 | 45.96 mm² | 0.74 mm² |
| 5% | 42 | 69 | 27.36 mm² | 0.00 mm² |
| 10% | 95 | 113 | 3.31 mm² | 0.00 mm² |

Zero in the table means zero uncorrectable points on the evaluated grid.

[Benchmark figure](heldout_2444.png) · [Frozen protocol](../../research/experiments/hal_rise/heldout_2444_protocol.json) · [Raw layouts, logs, CSV and report](heldout_2444_seeds10-39.tar.gz)

## Reproduce

Extract the archive into a dedicated directory and run the analysis from a Breakwater checkout.

```sh
mkdir -p heldout-input
tar -xzf docs/results/heldout_2444_seeds10-39.tar.gz -C heldout-input
python research/experiments/hal_rise/analyze_heldout.py heldout-input --out heldout-recomputed
```

The archive records the routing environment and preserves all 300 exported layouts and per-seed
logs. The export-only run omitted HAL plots and intermediate grid files. Its ten pilot exports and
23 overlapping held-out exports matched the full-artifact mode byte for byte. The 16 pooled
budget/radius cells and 60 seed/grid comparisons were independently checked against the score
table.

Archive SHA-256 `532b70865be3ae4d3c758c487e7cb304e005e2bd138b05a0ceddc7e9e770b34d`
