# Research material

This folder holds PACER's research workflows, kept apart from the library so that the package, its
examples and its documentation stay focused on what most users need. Nothing here is required to install
or use Breakwater.

| Folder | What it is |
| --- | --- |
| `experiments/hal_rise/` | HAL-RISE layout export, held-out benchmark analysis and circuit-level validation scripts, with the pinned HAL constraints |
| `experiments/burst_fit/` | Burst fitting on Google's public 2024 detection-event data |
| `experiments/m3/`, `experiments/local/` | Notes and a local runner for the M3/M4 studies |
| `regeneration/` | Fixtures and frozen readout tables used by `breakwater research regenerate`, the decision report and several tests |

The matching commands are under `breakwater research` (for example `breakwater research verify`); see
[docs/RESEARCH.md](../docs/RESEARCH.md) for the studies, their protocols and their results.

**Paths.** These folders moved here from the repository root in v0.12. Frozen protocols
(`packages/breakwater-pacer/src/breakwater_pacer/protocols/*.json`) and the usage lines of the scripts still give the old paths
(`experiments/...`, `regeneration/...`); they are never edited after freezing, so read those paths as
relative to this folder. The scripts themselves are kept byte-identical to the versions the published
results were produced with.
