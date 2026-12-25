# Breakwater

**Simulate, detect and mitigate particle-impact burst errors in quantum error correction.**

[![CI](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml/badge.svg)](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml)
[![Docs](https://github.com/Noro-Official/breakwater/actions/workflows/docs.yml/badge.svg)](https://noro-official.github.io/breakwater/)
[![PyPI](https://img.shields.io/pypi/v/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![Python](https://img.shields.io/pypi/pyversions/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Noro-Official/breakwater/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991551.svg)](https://doi.org/10.5281/zenodo.24991551)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_quickstart.ipynb)

Cosmic rays and other particle impacts on superconducting chips cause bursts of correlated errors across
many qubits, lasting tens to thousands of error-correction rounds. Standard QEC tools assume errors are
independent. Breakwater adds those bursts to the tools you already use: it injects physically sourced
bursts into any [Stim](https://github.com/quantumlib/Stim) circuit, finds and fits them in detection-event
data, makes [PyMatching](https://github.com/oscarhiggott/PyMatching), BP+OSD and Tesseract burst-aware, and
scores code layouts by how much chip area an impact can make uncorrectable.

<p align="center">
  <img src="https://raw.githubusercontent.com/Noro-Official/breakwater/main/docs/assets/burst_overview.png" alt="Detection-event fraction of a d = 7 surface code with and without a particle impact, and logical failure rate against code distance for a standard and a burst-informed decoder" width="88%">
</p>

<sub><b>a</b>, Detection events per round of a d = 7 surface-code memory after one simulated impact at round
10, against the same circuit without it. <b>b</b>, Logical failure rate of that impact for d = 3 to 9 under
burst-blind correlated matching and a reference decoder told the burst. Regenerate with
<code>python docs/assets/make_readme_figure.py</code>.</sub>

## Try it in a minute

```bash
pip install "breakwater-qec[open]"
breakwater evaluate my_circuit.stim      # would burst-aware decoding help this circuit?
```

```text
simulated burst              PyMatching (correlated)   Breakwater                difference
---------------------------------------------------------------------------------------------------------
strong, fades within a shot  1.85% (1.67%-2.05%)       0.98% (0.85%-1.12%)       1.9 times fewer failures
weaker, outlasts a shot      11.38% (10.95%-11.83%)    6.98% (6.64%-7.34%)       1.6 times fewer failures
no burst                     0.01% (0.00%-0.03%)       0.01% (0.00%-0.03%)       not resolved
```

<sub>Distance-7 surface code, 21 rounds, logical failures per shot, simulated bursts. No settings, and the decoder is
not told that, where or when a burst hit.</sub>

**Using PyMatching? Change one line:**

```python
import breakwater_qec as bw

matcher = bw.BurstAwareDecoder(circuit)          # instead of pymatching.Matching.from_detector_error_model(dem)
predictions = matcher.decode_batch(shots)        # the same
```

It takes a `stim.Circuit`, a `.stim` file, a detector error model or a Deltakit circuit, runs inside
[sinter](https://github.com/quantumlib/Stim/tree/main/glue/sample) by name, and picks Tesseract or BP+OSD for
color and qLDPC codes. **[Quickstart](https://github.com/Noro-Official/breakwater/blob/main/docs/QUICKSTART.md)** ·
[Colab](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_use_with_stim.ipynb)
· [Full documentation](https://noro-official.github.io/breakwater/)

Python 3.11 or newer on Linux, macOS or Windows. No account, hardware or private data is needed.

**Contents:** [How much it helps](#how-much-it-helps) · [Features](#features) · [Hold the merge](#hold-the-merge) ·
[Try it on your data](#try-it-on-your-data) · [Benchmarks](#benchmarks) · [Documentation](#documentation) ·
[Evidence and limits](#what-the-evidence-does-and-does-not-show) · [Citing](#citing) · [Contributing](#contributing)

## How much it helps

Against PyMatching's correlated matching, the strongest fast decoder that knows nothing about bursts, on surface codes
hit by a strong simulated burst:

| distance | PyMatching, correlated | Breakwater, no settings | |
|---|---|---|---|
| 5 | 1.95% | 1.50% | 1.3 times fewer failures |
| 7 | 0.335% | 0.173% | 1.9 times |
| 9 | 0.0346% | 0.0129% | 2.7 times |

For weak bursts there is no measurable gain, and color and qLDPC codes gain little or nothing so far. On ordinary shots
it does as well as PyMatching to within what 4 million shots can show (at d = 5), in 1.2 to 1.7 times the time.
All of this is simulation. The full comparison,
including Tesseract, BP+OSD, speed and what false alarms cost: [docs/DECODERS.md](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md).

### Hold the merge

Schedule lattice-surgery CNOTs around bursts: when a burst is flagged, keep the ZZ merge open while it decays.
In pre-registered simulations this restored distance scaling under bursts (failures fell 6.3-fold per
distance step with a 50-round hold, and not at all without it). Reproduce that from the published counts in
a few seconds, then plan your own schedule:

```bash
breakwater hold reproduce        # recomputes the result and checks it against the published files
breakwater hold plan -d 15       # held schedule, cost, and whether your burst regime was tested
breakwater hold assess --events run.b8 --circuit memory.stim   # would it help on your device?
```

See [docs/HOLD.md](https://github.com/Noro-Official/breakwater/blob/main/docs/HOLD.md).

## Joint reliability search

Compare complete protection, scheduling, sensing and decoding policies under a common failure target
and runtime budget with `bw.optimize_joint`. The [guide](docs/JOINT.md) and [example](examples/09_joint.py)
separate a PACER count replay from a synthetic four-way search.

## Features

| You have | Breakwater gives you | Start with |
| --- | --- | --- |
| A Stim circuit with qubit coordinates | The same circuit with relaxation, phase and measurement bursts that decay in space and time | [`examples/01`](https://github.com/Noro-Official/breakwater/blob/main/examples/01_bursts_in_any_circuit.py) |
| Your own Stim circuit and PyMatching or sinter loop | `add_bursts` (published bursts on top of your noise), `burst_matching` (a `pymatching.Matching` for a triggered burst) and `BurstAwareMatching` (no trigger) | [docs/STIM.md](https://github.com/Noro-Official/breakwater/blob/main/docs/STIM.md), [`examples/08`](https://github.com/Noro-Official/breakwater/blob/main/examples/08_use_with_stim.py) |
| Recorded detection events | Where the bursts are, their decay time, footprint and strength, and a calibrated burst model | [`examples/02`](https://github.com/Noro-Official/breakwater/blob/main/examples/02_fit_bursts.py) |
| Qubit-array monitoring traces (bit flips or charge-parity jumps) and muon-detector times, no QEC needed | A burst catalogue: rate, recovery time, footprint, strength and sensor coincidence, as a preset for any circuit | [`examples/07`](https://github.com/Noro-Official/breakwater/blob/main/examples/07_bursts_in_monitoring_data.py), [docs/MONITORING.md](https://github.com/Noro-Official/breakwater/blob/main/docs/MONITORING.md) |
| A matching decoder, or a sinter pipeline | The same decoder reweighted per candidate burst, 50 to 100 times faster than rebuilding Stim's error model, also as a sinter decoder (`sinter_decoders`) | [`examples/03`](https://github.com/Noro-Official/breakwater/blob/main/examples/03_burst_aware_decoding.py) |
| A color or qLDPC code, or only a detector error model | Burst-aware BP+OSD, Tesseract or your own decoder, and an approximate burst model that needs no circuit | [docs/DECODERS.md](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md) |
| Shots taken one after another, and bursts that outlast a shot | A decoder that remembers earlier shots (`StreamDecoder`): 1.2 to 1.9 times fewer failures than one shot at a time in simulation | [`examples/10`](https://github.com/Noro-Official/breakwater/blob/main/examples/10_memory_across_shots.py) |
| Rounds arriving one at a time | A compiled windowed decoder that finds the burst while it is happening (`windowed`) | [docs/DECODERS.md](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md) |
| A layout or a decoder of your own | A score on a frozen open benchmark against reference layouts and decoders | [`examples/04`](https://github.com/Noro-Official/breakwater/blob/main/examples/04_benchmark.py) |
| A lattice-surgery CNOT and a burst flag (or detection counts) | When to hold the ZZ merge and for how long, a calibrated syndrome trigger, the cost, and whether the published evidence covers your case | [`examples/05`](https://github.com/Noro-Official/breakwater/blob/main/examples/05_hold_the_merge.py) |
| A placed code layout (for example from HAL) | The chip area where an impact erases a logical operator, and which qubits to harden first | [HAL-RISE demo](https://github.com/Noro-Official/breakwater/tree/main/examples/hal_rise) |
| A design choice under uncertain burst physics | Whether the choice holds across the plausible range, and which measurement would settle it | [`examples/00`](https://github.com/Noro-Official/breakwater/blob/main/examples/00_quickstart.py) |

- **Sourced presets.** Burst parameters come from published measurements (Google Sycamore 2022 and Willow
  2024, gap-engineered devices 2025, the BAQIS tantalum array 2025, and two rate measurements), each with
  its source, converted to your circuit's units.
- **Honest decoders.** Every result records which decoder knew what. Decoders given the true burst are
  references, never presented as deployable.
- **Reproducible results.** Each run can be saved with its experiment file, provenance and a certificate
  that `breakwater check` re-verifies.

## Try it on your data

If you have recorded shots with their actual logical outcomes, one command tests whether burst-aware decoding
makes fewer errors on them. The report holds counts and settings, never your data:

```bash
breakwater trial --synthetic          # see a report on made-up data first
breakwater trial --circuit run.stim --events events.b8 --observables flips.01 \
    --preset willow_repetition_2024_fit --p-depol 0.05 --cycle-time-us 1.1 --out trial
```

We are looking for groups to run it, and want the result whatever it says: see
[docs/TRIAL.md](https://github.com/Noro-Official/breakwater/blob/main/docs/TRIAL.md).

## Benchmarks

- **Open layout and decoder benchmark.** Frozen tasks with reference layouts and decoders; submit your own
  with `breakwater bench`. See [docs/BENCHMARK.md](https://github.com/Noro-Official/breakwater/blob/main/docs/BENCHMARK.md).
- **Mitten burst replay v1 (bring your own decoder).** A fixed, detector-only simulation replay of persistent
  bursts on the Mitten [[300,60,14]] qLDPC code, with a seeded leaderboard of in-house baselines and the
  `ldpc` package's BP+OSD-0 over all 16,128 public records. It is a simulation benchmark, not a hidden test
  or a hardware result. See [docs/BYOD_BENCHMARK.md](https://github.com/Noro-Official/breakwater/blob/main/docs/BYOD_BENCHMARK.md).

## Documentation

Full documentation is at **[noro-official.github.io/breakwater](https://noro-official.github.io/breakwater/)**:
[getting started](https://github.com/Noro-Official/breakwater/blob/main/docs/GETTING_STARTED.md), [use with Stim, PyMatching and sinter](https://github.com/Noro-Official/breakwater/blob/main/docs/STIM.md), [decoders compared](https://github.com/Noro-Official/breakwater/blob/main/docs/DECODERS.md), [bursts in Stim circuits](https://github.com/Noro-Official/breakwater/blob/main/docs/BURSTS.md),
[API reference](https://github.com/Noro-Official/breakwater/blob/main/docs/API.md), [file formats](https://github.com/Noro-Official/breakwater/blob/main/docs/FORMATS.md) and
[API stability](https://github.com/Noro-Official/breakwater/blob/main/docs/API_STABILITY.md). Changes are listed in [CHANGELOG.md](https://github.com/Noro-Official/breakwater/blob/main/CHANGELOG.md).
PACER's own research workflows (archive verification, frozen protocols, the decision report) are a separate
package, [`breakwater-pacer`](https://github.com/Noro-Official/breakwater/tree/main/packages/breakwater-pacer), and in [`research/`](https://github.com/Noro-Official/breakwater/tree/main/research).

## What the evidence does and does not show

Breakwater reports its limits next to its results, and so does this page.

- **Placement (PACER).** In PACER's lattice-surgery CNOT simulations at d = 9, the typed protection layout had
  lower logical risk than deep (1.62x) and shallow (3.58x) layouts under a deployable correlated decoder, and
  this held across the whole robustness map. One archived result (the five-round reversal) did not replicate.
  Details: [research status](https://github.com/Noro-Official/breakwater/blob/main/docs/RESEARCH.md).
- **Hold the merge.** On 64 dose-matched impacts per distance (pre-registered, p = 1e-3), burst-hit CNOT
  failures under the standard schedule showed no resolved decrease from d = 9 to 15; with a 50-round hold
  they fell 6.3-fold [5.1, 8.2] per distance step, 230 times below the standard schedule at d = 15 (that Λ is
  a post-hoc summary; the frozen trend test returned GROWS). The benefit needs strong, fast-decaying
  relaxation bursts and weak burst dephasing, is fragile at d = 9, and a simple syndrome trigger kept only
  27% of it there. One simulated device model; see [docs/HOLD.md](https://github.com/Noro-Official/breakwater/blob/main/docs/HOLD.md).
- **Layout exposure (HAL-RISE).** Among routed HAL layouts of one [[24,4,4]] code within 2% of the cheapest
  hardware cost, choosing the least-exposed one cut static uncorrectable area from 45.96 to 0.74 mm². Static
  area is a geometric screen, not a logical error rate. In the first paired circuit-level check (one layout
  pair), the refined layout showed **no benefit with an ordinary decoder**: no resolved difference under
  Gaussian bursts, and a higher failure rate under hard-disk bursts. It was better (by 2.5 percentage points)
  only when the decoder was told about the burst. See [HAL-RISE](https://github.com/Noro-Official/breakwater/blob/main/docs/projects/HAL_RISE.md).
- **Hardware data (Google Willow 2024).** Breakwater searched all 2×10¹⁰ rounds of Google's public
  distance-29 repetition-code archive blind. It found 10 bursts (published: 6; rate interval 2.4 to 9.2 per
  10¹⁰), decaying in 517 µs (published range 400 to 700 µs) over about 35 qubits (published: roughly 30), and a
  holdout across experiments was consistent. Every event ships with the package. See
  [docs/WILLOW_2024.md](https://github.com/Noro-Official/breakwater/blob/main/docs/WILLOW_2024.md).
- **Simulation only.** Every recommendation is a simulation result under stated burst models. None has been
  validated on hardware.

## Citing

If Breakwater helps your work, please cite it using [CITATION.cff](https://github.com/Noro-Official/breakwater/blob/main/CITATION.cff) (GitHub's "Cite this
repository" button gives BibTeX; archived release DOI
[10.5281/zenodo.24991551](https://doi.org/10.5281/zenodo.24991551)) and the PACER paper, [arXiv:2611.14583](https://arxiv.org/abs/2611.14583).

## Contributing

Questions, bug reports and "does this work for my setup?" are all welcome as
[GitHub issues](https://github.com/Noro-Official/breakwater/issues). If you want help applying Breakwater to
your own circuit, layout or data, open an issue with the "Try it on my setup" template and we will work
through it with you. See [CONTRIBUTING.md](https://github.com/Noro-Official/breakwater/blob/main/CONTRIBUTING.md) for development setup, and
[SECURITY.md](https://github.com/Noro-Official/breakwater/blob/main/SECURITY.md) to report a vulnerability. Everyone taking part is expected to follow the
[code of conduct](https://github.com/Noro-Official/breakwater/blob/main/CODE_OF_CONDUCT.md).

Breakwater is the software arm of the [PACER](https://arxiv.org/abs/2611.14583) research program. HAL-RISE
is an independent PACER initiative that reads layouts from MIT EQuS's open-source HAL; it is not an EQuS
project.

## License

MIT. Published burst measurements and the PACER reproducibility package keep their own terms; see
[docs/LICENSES.md](https://github.com/Noro-Official/breakwater/blob/main/docs/LICENSES.md).
