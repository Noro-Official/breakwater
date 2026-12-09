# Changelog

All notable changes to Breakwater are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) from its first public release; see
[docs/API_STABILITY.md](docs/API_STABILITY.md) for what counts as public API.

## [Unreleased]

## [0.12.0] - first public release

### Added
- Burst injection for any Stim circuit with qubit coordinates (`breakwater_qec.stim_burst`): relaxation,
  phase and measurement bursts that decay in space and time, with presets taken from published devices.
- Burst finding and fitting in recorded detection events (`burst_fit`, `burst_window`), with numpy, numba
  and torch window-score backends.
- Burst-aware decoding: PyMatching models reweighted per candidate burst (`burst_reweight`, `burst_decode`).
- Static exposure maps and hardening order for placed layouts, including the HAL-RISE adapter for layouts
  from MIT EQuS's open-source HAL (`breakwater hal-rise`).
- Reliability and power planning (`bw.reliability`, `breakwater power`).
- An open benchmark with reference layouts and decoders (`breakwater bench`), and the Mitten burst replay v1
  bring-your-own-decoder benchmark for qLDPC decoders ([docs/BYOD_BENCHMARK.md](docs/BYOD_BENCHMARK.md)).
- Experiment files, provenance records and checkable result certificates (`breakwater run`, `certify`,
  `check`).
- Reproduction of PACER's archived analyses from per-event data (`breakwater verify`).
- Documentation site, Colab quickstart and worked examples.

### Changed
- PACER research commands are grouped under `breakwater research` (the old names still work), and the
  research folders `experiments/` and `regeneration/` moved to `research/`.
- Code formatted and linted with ruff; the package ships a `py.typed` marker.
