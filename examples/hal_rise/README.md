# HAL-RISE fixed-budget interoperability demo

This demo compares routed layouts for the same [[24,4,4]] generalized toric code. It uses static
uncorrectable erasure area at a burst radius of four pitches and one HAL complexity cap, set to 102%
of the cheapest routed original. A refinement can compete once it has been rerouted and scored by
HAL. The notebook recomputes the decisions and figures from the included PlacedCode exports.

## Run the demo

From the repository root with Python 3.12:

```sh
python -m pip install -r examples/hal_rise/requirements.txt -e .
breakwater hal-rise examples/hal_rise/layouts --out hal-rise-report --require-routed
cd examples/hal_rise
jupyter execute hal_rise_demo.ipynb
```

The notebook also runs interactively with a Python 3 kernel from this environment. It writes
`pareto_frontier.png` and `exposure_maps.png` in the working directory. The CLI writes its sweep
and `hal_rise_comparison.json`, which records decisions at four radii and four tolerances. If the
exporter log accompanies the layouts, the report includes it so routing failures and moved
placements remain visible. For the same impact domain across each code's layouts, add
`--common-grid`. Repeat with `--grid-divisions 8` or `16` to check numerical sensitivity.


## Pilot result

HAL rerouted all five refined placements, retained their coordinates, and returned a hardware
complexity score for each. At four pitches on the default grid, the cheapest original and the
best eligible original were both circular seed 0, with 46.0 mm² of static uncorrectable area
at cost 1.758. The best eligible rerouted refinement was spring seed 0, with 16.4 mm² at cost
1.779. Two of the five refinements met the fixed cap of 1.793. With a common grid at 16 steps
per pitch, the same two layouts were selected and their estimated areas were 46.6 and 17.1 mm².

Separately, recomputing exposure on the 50 archived original layouts in run 45326532716 reproduced
the 76.0 to 46.0 mm² improvement from selection at the same 2% tolerance. The rerouting pilot
covers seed 0 and is an interoperability demonstration.

## Regenerate the layouts with HAL

The fixtures are a small pilot across HAL's five algorithms with seed 0. They were generated
with EQuS HAL at `6fa604d0e2d526fd782f2eeb4c0f2de9cbc3088f` and NumPy 2.2.6. The comparison
uses the realized HAL layout coordinates and cost data. The archived 50-layout selection study
is a separate original-layout cohort.

With a checkout of the pinned HAL source and the repository root as the working directory:

```sh
python -m pip install -c research/experiments/hal_rise/constraints.txt -e . \
  "hal @ git+https://github.com/EQuS/HAL@6fa604d0e2d526fd782f2eeb4c0f2de9cbc3088f"
HAL_SRC=/path/to/pinned/HAL QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONHASHSEED=0 \
  python research/experiments/hal_rise/export_layouts.py pilot-layouts --codes '[[24, 4, 4]]' --seeds 1 --refine 4
breakwater hal-rise pilot-layouts --out pilot-report --require-routed
```

For a prospective seed split, record the design radius and cost tolerances before evaluating
held-out seeds. Use `--seeds 30 --seed-start 10` to evaluate seeds 10–39, disjoint from the
existing seeded study. Freeze the code list and grid settings for that run and retain the
full export logs, including unsuccessful routing attempts.

The cost is HAL's modeled hardware complexity. The heat maps use a deterministic grid and assume
simultaneous known data erasures, a circular footprint, and a 1.15 mm pitch. Circuit timing,
partial faults, and check readout errors require a separate analysis.
