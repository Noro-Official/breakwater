# Breakwater

Breakwater simulates, detects and mitigates burst errors from particle impacts in quantum error correction.

[![CI](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml/badge.svg)](https://github.com/Noro-Official/breakwater/actions/workflows/ci.yml)
[![Docs](https://github.com/Noro-Official/breakwater/actions/workflows/docs.yml/badge.svg)](https://noro-official.github.io/breakwater/)
[![PyPI](https://img.shields.io/pypi/v/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![Python](https://img.shields.io/pypi/pyversions/breakwater-qec)](https://pypi.org/project/breakwater-qec/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Noro-Official/breakwater/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991551.svg)](https://doi.org/10.5281/zenodo.24991551)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_quickstart.ipynb)

When a cosmic ray or other particle hits a superconducting chip, it can cause correlated errors across many
qubits that last from tens to thousands of error-correction rounds. Most QEC tools assume errors are
independent, so they don't model these bursts at all. Breakwater adds them to the tools you already use. It
can inject bursts with published parameters into any [Stim](https://github.com/quantumlib/Stim) circuit,
find and fit bursts in detection-event data, decode with burst-aware
[PyMatching](https://github.com/oscarhiggott/PyMatching) models, and score code layouts by how much chip
area a single impact can make uncorrectable.

<p align="center">
  <img src="https://raw.githubusercontent.com/Noro-Official/breakwater/main/docs/assets/burst_overview.png" alt="Detection-event fraction of a d = 7 surface code with and without a particle impact, and logical failure rate against code distance for a standard and a burst-informed decoder" width="88%">
</p>

<sub><b>a</b>, Detection events per round of a d = 7 surface-code memory after one simulated impact at round
10, against the same circuit without it. <b>b</b>, Logical failure rate of that impact for d = 3 to 9 under a
standard matching decoder and a reference decoder told the burst. Regenerate with
<code>python docs/assets/make_readme_figure.py</code>.</sub>

## Install

```bash
pip install "breakwater-qec[open]"     # with Stim and PyMatching (recommended)
pip install breakwater-qec              # exposure, reliability and planning only (numpy + scipy)
```

You need Python 3.11 or newer. It runs on Linux, macOS and Windows without any account, hardware or private
data.

## Quick start

This adds a burst to a standard Stim surface-code memory circuit and compares logical failure rates:

```python
import stim
from breakwater_qec.stim_burst import Burst, failure_rates

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=20,
                                 after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)

# An impact at the centre of the patch in round 5, decaying over 10 rounds and 2.5 coordinate units.
burst = Burst(x=5, y=5, onset=5, length=2.5, tau=10, p_depol=0.08, p_phase=0.08)
print(failure_rates(circuit, burst, shots=4000))   # D0: standard decoder, F: decoder told the burst
```

### Already using Stim and PyMatching?

You can keep your circuit and your decoding loop. Breakwater puts a published burst on top of your noise
and gives you back an ordinary `pymatching.Matching` that accounts for it. The
[guide](https://noro-official.github.io/breakwater/STIM/) and a
[Colab notebook](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_use_with_stim.ipynb)
walk through it.

```python
import breakwater_qec as bw

burst = dict(preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)
noisy = bw.add_bursts(circuit, at=(3, 3), onset=0, **burst)          # your circuit + a burst
matcher = bw.burst_matching(circuit, at=(3, 3), onset=0, **burst)    # a trigger said where and when
decoder = bw.BurstAwareMatching(circuit, **burst)                    # no trigger: estimated per shot
predictions = decoder.decode_batch(shots)                            # same call as PyMatching
```

Both decoders also work inside `sinter.collect` through `breakwater_qec.sinter_decoders`.

If you don't use Stim, you can still ask a whole question in one call:

```python
import breakwater_qec as bw

result = bw.exposure(bw.Device.surface_code(5), radius_mm=[2.0, 4.0, 6.0], protect=3)
print(result.report())     # the table, the assumptions it rests on, and the code that reproduces it
result.save("run1")        # experiment file, CSV, report, provenance and a checkable certificate
```

Everything here is also available from the command line. Run `breakwater --help` to see the commands.

### Hold the merge

Breakwater can schedule lattice-surgery CNOTs around bursts. When a burst is flagged, the ZZ merge stays
open while the burst decays. In pre-registered simulations this brought back distance scaling under bursts.
With a 50-round hold, failures fell 6.3-fold per distance step. Without the hold they didn't fall at all.
You can reproduce that from the published counts in a few seconds and then plan your own schedule:

```bash
breakwater hold reproduce        # recomputes the result and checks it against the published files
breakwater hold plan -d 15       # held schedule, cost, and whether your burst regime was tested
breakwater hold assess --events run.b8 --circuit memory.stim   # would it help on your device?
```

The details are in [docs/HOLD.md](https://github.com/Noro-Official/breakwater/blob/main/docs/HOLD.md).

## What you can do with it

| You have | Breakwater gives you | Start with |
| --- | --- | --- |
| A Stim circuit with qubit coordinates | The same circuit with relaxation, phase and measurement bursts that decay in space and time | [`examples/01`](https://github.com/Noro-Official/breakwater/blob/main/examples/01_bursts_in_any_circuit.py) |
| Your own Stim circuit and PyMatching or sinter loop | `add_bursts` (published bursts on top of your noise), `burst_matching` (a `pymatching.Matching` for a triggered burst) and `BurstAwareMatching` (no trigger) | [docs/STIM.md](https://github.com/Noro-Official/breakwater/blob/main/docs/STIM.md), [`examples/08`](https://github.com/Noro-Official/breakwater/blob/main/examples/08_use_with_stim.py) |
| Recorded detection events | Where the bursts are, their decay time, footprint and strength, and a calibrated burst model | [`examples/02`](https://github.com/Noro-Official/breakwater/blob/main/examples/02_fit_bursts.py) |
| Qubit-array monitoring traces (bit flips or charge-parity jumps) and muon-detector times, no QEC needed | A burst catalogue: rate, recovery time, footprint, strength and sensor coincidence, as a preset for any circuit | [`examples/07`](https://github.com/Noro-Official/breakwater/blob/main/examples/07_bursts_in_monitoring_data.py), [docs/MONITORING.md](https://github.com/Noro-Official/breakwater/blob/main/docs/MONITORING.md) |
| A matching decoder, or a sinter pipeline | The same decoder reweighted per candidate burst, 50 to 100 times faster than rebuilding Stim's error model, also as a sinter decoder (`sinter_decoders`) | [`examples/03`](https://github.com/Noro-Official/breakwater/blob/main/examples/03_burst_aware_decoding.py) |
| A layout or a decoder of your own | A score on a frozen open benchmark against reference layouts and decoders | [`examples/04`](https://github.com/Noro-Official/breakwater/blob/main/examples/04_benchmark.py) |
| A lattice-surgery CNOT and a burst flag (or detection counts) | When to hold the ZZ merge and for how long, a calibrated syndrome trigger, the cost, and whether the published evidence covers your case | [`examples/05`](https://github.com/Noro-Official/breakwater/blob/main/examples/05_hold_the_merge.py) |
| A placed code layout (for example from HAL) | The chip area where an impact erases a logical operator, and which qubits to harden first | [HAL-RISE demo](https://github.com/Noro-Official/breakwater/tree/main/examples/hal_rise) |
| A design choice under uncertain burst physics | Whether the choice holds across the plausible range, and which measurement would settle it | [`examples/00`](https://github.com/Noro-Official/breakwater/blob/main/examples/00_quickstart.py) |

The burst parameters come from published measurements: Google Sycamore 2022 and Willow 2024,
gap-engineered devices from 2025, the BAQIS tantalum array from 2025, and two rate measurements. Each preset
keeps its source and is converted to your circuit's units.

Every result records what each decoder was told. A decoder that is given the true burst is a reference
point. It is never presented as something you could deploy.

Any run can be saved with its experiment file, its provenance and a certificate, which
`breakwater check` can verify again later.

## Benchmarks

There is an open benchmark for layouts and decoders with frozen tasks and reference entries. You can submit
your own with `breakwater bench`. See [docs/BENCHMARK.md](https://github.com/Noro-Official/breakwater/blob/main/docs/BENCHMARK.md).

The Mitten burst replay v1 is a bring-your-own-decoder benchmark. It is a fixed, detector-only simulation
replay of persistent bursts on the Mitten [[300,60,14]] qLDPC code. Its seeded leaderboard has our own
baselines plus BP+OSD-0 from the `ldpc` package, run over all 16,128 public records. It is a simulation
benchmark. It isn't a hidden test set or a hardware result. See
[docs/BYOD_BENCHMARK.md](https://github.com/Noro-Official/breakwater/blob/main/docs/BYOD_BENCHMARK.md).

## Documentation

The full documentation is at [noro-official.github.io/breakwater](https://noro-official.github.io/breakwater/).
Good places to start are [getting started](https://github.com/Noro-Official/breakwater/blob/main/docs/GETTING_STARTED.md),
[use with Stim, PyMatching and sinter](https://github.com/Noro-Official/breakwater/blob/main/docs/STIM.md),
[bursts in Stim circuits](https://github.com/Noro-Official/breakwater/blob/main/docs/BURSTS.md),
the [API reference](https://github.com/Noro-Official/breakwater/blob/main/docs/API.md),
[file formats](https://github.com/Noro-Official/breakwater/blob/main/docs/FORMATS.md) and
[API stability](https://github.com/Noro-Official/breakwater/blob/main/docs/API_STABILITY.md).
Changes are listed in [CHANGELOG.md](https://github.com/Noro-Official/breakwater/blob/main/CHANGELOG.md).

PACER's own research workflows (archive verification, frozen protocols and the decision report) live under
`breakwater research` and in [`research/`](https://github.com/Noro-Official/breakwater/tree/main/research).

## What the evidence shows, and what it doesn't

We try to report the limits of each result next to the result itself.

### Placement (PACER)

In PACER's lattice-surgery CNOT simulations at d = 9, the typed protection layout had lower logical risk
than the deep layout (1.62x) and the shallow layout (3.58x) under a deployable correlated decoder. This held
across the whole robustness map. One archived result, the five-round reversal, did not replicate. The
[research status](https://github.com/Noro-Official/breakwater/blob/main/docs/RESEARCH.md) page has the
details.

### Hold the merge

We ran 64 dose-matched impacts per distance, pre-registered, at p = 1e-3. Under the standard schedule,
burst-hit CNOT failures showed no resolved decrease from d = 9 to 15. With a 50-round hold they fell 6.3-fold
[5.1, 8.2] per distance step and ended up 230 times below the standard schedule at d = 15. That Λ is a
post-hoc summary. The frozen trend test itself returned GROWS.

The benefit needs strong relaxation bursts that decay quickly, with weak burst dephasing. It is fragile at
d = 9, where a simple syndrome trigger kept only 27% of it. All of this comes from one simulated device
model. See [docs/HOLD.md](https://github.com/Noro-Official/breakwater/blob/main/docs/HOLD.md).

### Layout exposure (HAL-RISE)

We looked at routed HAL layouts of one [[24,4,4]] code that were within 2% of the cheapest hardware cost.
Picking the least exposed of them cut static uncorrectable area from 45.96 to 0.74 mm². Static area is a
geometric screen, though, not a logical error rate.

In the first paired circuit-level check, on one layout pair, the refined layout showed no benefit with an
ordinary decoder. There was no resolved difference under Gaussian bursts, and the failure rate went up under
hard-disk bursts. It only did better, by 2.5 percentage points, when the decoder was told about the burst.
See [HAL-RISE](https://github.com/Noro-Official/breakwater/blob/main/docs/projects/HAL_RISE.md).

### Hardware data (Google Willow 2024)

Breakwater searched all 2×10¹⁰ rounds of Google's public distance-29 repetition-code archive blind. It found
10 bursts where the paper reported 6, with a rate interval of 2.4 to 9.2 per 10¹⁰. They decayed in 517 µs
(the published range is 400 to 700 µs) and covered about 35 qubits (published: roughly 30). A holdout across
experiments agreed. Every event ships with the package. See
[docs/WILLOW_2024.md](https://github.com/Noro-Official/breakwater/blob/main/docs/WILLOW_2024.md).

### Simulation only

Every recommendation here is a simulation result under stated burst models. None of them has been checked
on hardware yet.

## Citing

If Breakwater helps your work, please cite it using
[CITATION.cff](https://github.com/Noro-Official/breakwater/blob/main/CITATION.cff). GitHub's "Cite this
repository" button gives you BibTeX, and the archived release DOI is
[10.5281/zenodo.24991551](https://doi.org/10.5281/zenodo.24991551). Please also cite the PACER paper,
[arXiv:2611.14583](https://arxiv.org/abs/2611.14583).

## Contributing

Questions, bug reports and "does this work for my setup?" are all welcome as
[GitHub issues](https://github.com/Noro-Official/breakwater/issues). If you'd like help applying Breakwater to
your own circuit, layout or data, open an issue with the "Try it on my setup" template and we'll work through
it with you. [CONTRIBUTING.md](https://github.com/Noro-Official/breakwater/blob/main/CONTRIBUTING.md) covers
development setup, and [SECURITY.md](https://github.com/Noro-Official/breakwater/blob/main/SECURITY.md)
explains how to report a vulnerability. Everyone taking part is expected to follow the
[code of conduct](https://github.com/Noro-Official/breakwater/blob/main/CODE_OF_CONDUCT.md).

Breakwater is the software side of the [PACER](https://arxiv.org/abs/2611.14583) research program. HAL-RISE
is a separate PACER project that reads layouts from MIT EQuS's open-source HAL. It is not an EQuS project.

## License

MIT. Published burst measurements and the PACER reproducibility package keep their own terms. See
[docs/LICENSES.md](https://github.com/Noro-Official/breakwater/blob/main/docs/LICENSES.md).
