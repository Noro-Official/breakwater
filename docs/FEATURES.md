# What Breakwater can do

| You have | Breakwater gives you | Start with |
| --- | --- | --- |
| A Stim circuit with qubit coordinates | The same circuit with relaxation, phase and measurement bursts that decay in space and time | [`examples/01`](https://github.com/Noro-Official/breakwater/blob/main/examples/01_bursts_in_any_circuit.py) |
| Your own Stim circuit and PyMatching or sinter loop | `add_bursts` (published bursts on top of your noise), `burst_matching` (a `pymatching.Matching` for a triggered burst) and `BurstAwareMatching` (no trigger) | [STIM.md](STIM.md), [`examples/08`](https://github.com/Noro-Official/breakwater/blob/main/examples/08_use_with_stim.py) |
| Recorded detection events | Where the bursts are, their decay time, footprint and strength, and a calibrated burst model | [`examples/02`](https://github.com/Noro-Official/breakwater/blob/main/examples/02_fit_bursts.py) |
| Qubit-array monitoring traces (bit flips or charge-parity jumps) and muon-detector times, no QEC needed | A burst catalogue: rate, recovery time, footprint, strength and sensor coincidence, as a preset for any circuit | [`examples/07`](https://github.com/Noro-Official/breakwater/blob/main/examples/07_bursts_in_monitoring_data.py), [MONITORING.md](MONITORING.md) |
| A matching decoder, or a sinter pipeline | The same decoder reweighted per candidate burst, 50 to 100 times faster than rebuilding Stim's error model, also as a sinter decoder (`sinter_decoders`) | [`examples/03`](https://github.com/Noro-Official/breakwater/blob/main/examples/03_burst_aware_decoding.py) |
| A color or qLDPC code, or only a detector error model | Burst-aware BP+OSD, Tesseract or your own decoder, and an approximate burst model that needs no circuit | [DECODERS.md](DECODERS.md) |
| Shots taken one after another, and bursts that outlast a shot | A decoder that remembers earlier shots (`StreamDecoder`): 1.2 to 1.9 times fewer failures than one shot at a time in simulation | [`examples/11`](https://github.com/Noro-Official/breakwater/blob/main/examples/11_memory_across_shots.py) |
| Rounds arriving one at a time | A compiled windowed decoder that finds the burst while it is happening (`windowed`) | [DECODERS.md](DECODERS.md) |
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
