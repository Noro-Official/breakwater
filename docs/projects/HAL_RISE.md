# HAL-RISE: correlated-error exposure of hardware-aware layouts

HAL-RISE is a subproject of Breakwater, the software side of the PACER research program. It asks how the
physical layout of a quantum error-correcting code changes its exposure to spatially correlated bursts,
such as the quasiparticle bursts that follow particle impacts in superconducting processors.

It builds on MIT EQuS's open-source Hardware-Aware Layout package (HAL, https://github.com/EQuS/HAL, MIT
licence), which places and routes the Tanner graphs of arbitrary codes on tiered superconducting hardware
and scores the result by hardware cost. HAL answers whether a code can be wired. HAL-RISE adds a second
question for the same layout: where on the chip an impact would do damage that no decoder can undo.

HAL-RISE is an independent PACER initiative that uses HAL as an unmodified external dependency. It is not
an official EQuS project or collaboration.

## Where it sits

| Component | Responsibility |
|---|---|
| EQuS HAL | Hardware-feasible placement and routing; hardware complexity (tiers, coupler length, face switches, TSVs) |
| `breakwater_qec.hal_rise` | Burst exposure of a placed code; protection allocation under a budget |
| Breakwater core | Paired logical-risk estimates, uncertainty and robustness, once circuit-level simulations exist |

Layouts cross the boundary as `PlacedCode` JSON files (format `breakwater.placed_code/1`): Hx and Hz, and a
position for every data and check qubit, with HAL's hardware metrics and provenance attached. Only
`hal_rise/hal_adapter.py` touches HAL objects, and it runs only where HAL is installed. Breakwater never
loads HAL's pickled artifacts. The adapter never assumes which check nodes are X and which are Z. It
accepts a numbering rule (qldpc's, or HAL's own for generalized toric codes) only if the rule reproduces
every check's support exactly, otherwise matches supports one by one, and raises on any ambiguity. The
ambiguity is real: generalized toric codes can have an X and a Z check on the same qubits.

## The exposure model

An impact at a point hits every qubit within a radius; hit data qubits are erased. Impact points form a
deterministic grid over the chip. The reported continuous areas are grid estimates.

For each footprint HAL-RISE computes how many independent X- and Z-type logical operators are supported on
the erased data qubits, by rank arithmetic over GF(2):

    kx = |S| - rank(Hz[:, S]) - rank(Hx) + rank(Hx[:, not S])

and symmetrically for kz. An erasure is correctable exactly when both are zero. The headline quantity is
the uncorrectable area, the chip area (mm^2) where an impact erases a logical's support. Times an impact
rate per unit area it is a rate of bursts that even a decoder told the footprint cannot correct, which is
the erasure-limit counterpart of PACER's oracle decoders.

Also reported: hit area, mean and maximum data qubits hit, check qubits hit, and how many Tanner-graph
components a footprint touches. A local layout turns a burst into one cluster; a layout that brings
Tanner-distant qubits together turns it into several apparently independent faults.

Positions are scaled so the median nearest-neighbour spacing equals PACER's 1.15 mm pitch. Radii are given
in pitches, because HAL-RISE has no calibrated footprint of its own. A second scaling rule, a fixed size
per HAL grid cell, is available for comparisons at equal wiring pitch.

## What the model leaves out

Partial hits and PACER's gap-dependent strength. Duration and timing (PACER finds report errors at merge
boundaries drive lattice-surgery risk; that mechanism is invisible to a memory-erasure screen). Faults on
check qubits, which are counted but not used in the correctability test. Background noise. Static
exposure is a screen for which layouts deserve circuit-level simulation, not a logical error rate.

## First experiment: layout sweep

`research/experiments/hal_rise/export_layouts.py` places and routes generalized toric codes from HAL's own table
([[24,4,4]], [[42,6,6]], [[72,8,8]], [[144,12,12]]) and HAL's [[16,2,4]] radial code under each HAL
layout option, with three seeds for the stochastic spring layout. `breakwater hal-rise` then computes
exposure profiles at radii of one to four pitches, alongside native rotated surface codes of matching
distance. The question is whether layouts of similar hardware cost differ in uncorrectable area, which
would make burst exposure a design axis HAL could expose next to hardware complexity.

Run it with the `hal-rise` workflow (manual dispatch). Outputs go to the `results` branch under
`hal_rise/run_<id>/`, with the exported layouts, the sweep tables and a `pip freeze` of the environment.

## First results (run 45184044366)

All 35 layouts placed, routed and exported. Layouts of nearly equal HAL hardware complexity differ
several-fold in uncorrectable area: for [[24,4,4]] at a four-pitch burst radius, three layouts with
complexity 1.75 to 1.79 leave 76, 46 and 13 mm^2 uncorrectable, and two spring seeds of [[42,6,6]] with
equal complexity give 0 and 24 mm^2. Seed-to-seed spread is as large as algorithm-to-algorithm spread, so
choosing among equal-cost layouts could reduce exposure for free. (That run also suggested complexity does
not order layouts by exposure; the seeded sweep below shows this holds for [[24,4,4]] but not [[42,6,6]].) Codes of distance 8 and 12 show essentially no uncorrectable area up to four pitches. Full tables
and caveats: [docs/results/hal_rise_sweep_run45184044366.md](../results/hal_rise_sweep_run45184044366.md).

A seeded sweep of 150 layouts (run 45326532716) refines this: selection within 2% of the cheapest
layout's complexity lowers uncorrectable area for [[24,4,4]] (76.0 to 46.0 mm^2 at four pitches) and
[[42,6,6]] (20.6 to 0 mm^2), and complexity and exposure turn out to be moderately related for [[42,6,6]]
though not for [[24,4,4]]. Details: [docs/results/hal_rise_sweep_run45326532716.md](../results/hal_rise_sweep_run45326532716.md).

Earlier plan, now partly done: many seeds per algorithm so the spread has a distribution rather than a handful of points, then
exposure-aware selection among equal-cost layouts, then circuit-level simulation of the best and worst
layouts of one code to see whether static exposure predicts logical risk.

## Selection and faster protection

`hal_rise/selection.py` picks, per code, the least-exposed layout among those whose hardware complexity is
within a tolerance (default 2%) of the cheapest, and lists the Pareto front of complexity against
uncorrectable area. Applied to run 45184044366 at a four-pitch radius, it chooses a [[24,4,4]] layout with
46 mm^2 uncorrectable where the cheapest layout has 76 mm^2. With seven layouts per code few are eligible,
so the `hal-rise` workflow now takes a seed count and runs one job per code to give selection real choice.

Greedy protection computes the burst census once and re-tests only the footprints a candidate qubit
touches; it makes the same choices as the direct version (tested) about eight times faster at d = 5.

## Refinement inside the placement

Selection only chooses among layouts HAL already made. Refinement (`hal_rise/refine.py`) changes the
placement itself. It permutes qubits over the sites HAL chose, swapping data with data and checks with
checks, so the occupied grid and the chip's footprint stay the same. A swap is kept when it lowers the
uncorrectable area at the design radius, keeps total coupler length at or below the original, and keeps the
longest coupler within 25% of the original's.

On the 50 stored [[24,4,4]] layouts of the seeded sweep (design radius 4 pitches, 1,000 proposed swaps
each), refinement lowered the uncorrectable area from a mean of 38.7 to 23.2 mm², a median reduction of 42%.
Total coupler length never went up. No layout got worse at 1, 2 or 3 pitches, and the mean at 3 pitches fell
from 4.0 to 0.8 mm². HAL's cheapest layout (spring, seed 2) went from 76.0 to 36.6 mm². Selection had
reached 46.0 mm² within 2% of that layout's cost.

| HAL algorithm | mean area before (mm²) | after (mm²) |
|---|---|---|
| circular | 46.0 | 35.9 |
| community | 48.0 | 24.8 |
| grid | 35.4 | 20.6 |
| spectral | 13.3 | 3.9 |
| spring | 50.8 | 31.0 |

On the 50 stored [[42,6,6]] layouts (same settings), the mean fell from 18.4 to 3.8 mm². Layouts with no
uncorrectable area at 4 pitches went from 1 to 25, and the median reduction among the others was 98%.
Again total coupler length never went up and no layout got worse at 1, 2 or 3 pitches. Circular and grid
layouts all reached zero; community layouts moved least (20.5 to 13.2 mm² on average). HAL's single cheapest
layout, a community layout, did not improve. Selection had already found a zero-area layout within 2% of its
cost, so for this code refinement widens the choice of zero-exposure layouts rather than beating selection.

| HAL algorithm | [[42,6,6]] mean area before (mm²) | after (mm²) |
|---|---|---|
| circular | 26.1 | 0.0 |
| community | 20.5 | 13.2 |
| grid | 3.6 | 0.0 |
| spectral | 27.2 | 0.5 |
| spring | 14.4 | 5.1 |

The search evaluates moves incrementally. A check-qubit swap cannot change the uncorrectable area, since
only data erasures enter the correctability test, so it needs only a wiring check. A data swap changes only
the impact points that hit exactly one of the two qubits, so only those are re-tested. The search makes the
same choices as a full re-evaluation (tested), about 7.6 times faster on [[42,6,6]].

### After re-routing in HAL (run of 24 November 2026)

The gain survives routing, and HAL rates the refined layouts slightly cheaper. Each refined placement was
written back into a fresh HAL placement and routed by HAL, 10 seeds per algorithm, design radius 4 pitches.
HAL kept the refined positions in every case (150 of 150).

| code | mean uncorrectable area (mm², 4 pitches) | median change in HAL complexity | layouts HAL rates costlier |
|---|---|---|---|
| [[24,4,4]] | 44.8 → 23.0 | −0.064 | 21 of 50 |
| [[42,6,6]] | 22.2 → 10.0 | −0.063 | 2 of 50 |
| [[72,8,8]] | 1.6 → 0.0 | −0.056 | 5 of 50 |

With refined layouts in the pool, selection within 2% of the cheapest layout picks, for [[24,4,4]], a
refined spring layout with 33.6 mm² uncorrectable at complexity 1.637. Without them it picks 46.0 mm² at
1.758. For [[42,6,6]] and [[72,8,8]] both pools reach zero uncorrectable area, and the refined pick is
cheaper (1.948 against 1.988, and 2.348 against 2.432). Exposure-aware refinement therefore lowers burst
exposure without raising HAL's own hardware cost. That is the result an upstream proposal to HAL can rest
on. Table: [docs/results/hal_rise_refine.md](../results/hal_rise_refine.md).

## Validation

- Erasure test against brute force on every one of the 511 erasure sets of the d = 3 surface code, and on
  random sets at d = 5.
- Local bursts never erase a surface-code logical while the disc is smaller than the patch; large discs do.
- Greedy protection never increases the uncorrectable area.
- Refinement never increases it, never lengthens total wiring, and only permutes the original sites (tested).
- The adapter, run on a stand-in for a HAL layout, recovers every check's type and position, refuses a
  check that matches no row, and refuses codes whose check types no verified rule can settle.
- Every exported generalized toric code is checked against its [[n, k]] label before analysis, and the
  radial code was confirmed as [[16, 2]].

## Fixed-budget interoperability demo

The [HAL-RISE demo](../../examples/hal_rise/README.md) runs from routed PlacedCode exports with
Breakwater and includes the optional HAL regeneration procedure. The CLI writes
`hal_rise_comparison.json` with the cheapest routed original, the best eligible original, and the best
eligible rerouted refinement. Both candidates use the same cap relative to the cheapest original.
The report carries the exporter log when present and supports denser or common impact grids for
sensitivity checks.

## Campaign A held-out results

- The [fixed-budget layout benchmark](../results/heldout_2444.md) found 45.96 → 0.74 mm² of
  four-pitch static uncorrectable area at the 2% HAL complexity cap.
- The [paired circuit validation](../results/circuit_2444.md) found a +0.446 percentage point
  change under persistent Gaussian bursts with ordinary decoding (95% paired interval
  [−0.696, +1.605]). Under hard-disk bursts, the effect changed sign with burst-informed decoding.
- The [campaign checkpoint](../results/hal_rise_campaign_a/README.md) indexes raw data, pilot
  artifacts, verification scripts, and open questions.

## Possible upstream contribution

If burst exposure separates layouts of equal hardware cost, the natural contribution to HAL is small: an
optional exposure metric beside `benchmark()`, computed from the placed positions and the parity checks,
with no new dependencies. That would be offered to the HAL maintainers as a proposal; nothing here assumes
they will want it.
