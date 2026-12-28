# Use with Stim, PyMatching and sinter

Breakwater fits into the tools you already use. You keep your own `stim.Circuit`, your own noise model
and your own decoding loop. Breakwater adds burst noise on top, and gives you a PyMatching matcher that
knows about the burst.

```bash
pip install "breakwater-qec[open]"      # stim + pymatching
pip install "breakwater-qec[sinter]"    # also sinter >= 1.16
```

[Open the notebook in Colab](https://colab.research.google.com/github/Noro-Official/breakwater/blob/main/examples/colab_use_with_stim.ipynb){ .md-button }
or run `python examples/08_use_with_stim.py` (about 10 seconds).

## The whole thing in 15 lines

```python
import pymatching, stim
import breakwater_qec as bw

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=7, rounds=21,
                                 after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
burst = dict(preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)

noisy = bw.add_bursts(circuit, at=(3, 3), onset=0, **burst)          # 1. bursts on top of your noise
shots, observed = noisy.compile_detector_sampler(seed=1).sample(20_000, separate_observables=True)

decoders = {
    "burst-blind": pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True)),
    "trigger":     bw.burst_matching(circuit, at=(3, 3), onset=0, **burst),   # 2. a pymatching.Matching
    "no trigger":  bw.BurstAwareMatching(circuit, **burst),                    # 3. same interface
}
decoders["burst-blind, correlated"] = bw.burst_matching(circuit)
for name, m in decoders.items():
    print(name, (m.decode_batch(shots) != observed).any(axis=1).mean())
```

On a distance-7 surface code with a Willow-like burst near one corner (5% depolarising at the impact
point, seed 1, 20,000 shots), this prints:

| decoder | logical failure per shot |
|---|---|
| PyMatching, burst-blind | 0.0194 |
| PyMatching correlated, burst-blind | 0.0125 |
| PyMatching correlated, told where and when (`burst_matching`) | 0.0052 |
| Breakwater, no trigger (`BurstAwareMatching`) | 0.0051 |

The fair baseline is the second row: PyMatching's own correlated matching, which knows nothing about bursts.
Without being told anything, the burst-aware decoder does as well as one with a perfect trigger.
[DECODERS.md](DECODERS.md) has the comparison across distances, strengths and codes.
The numbers depend on the burst strength you choose (see [Strength](#strength) below).

## 1. `add_bursts`: burst noise on any circuit

```python
noisy = bw.add_bursts(circuit, preset="sycamore_2022")                      # centre, round 0
noisy = bw.add_bursts(circuit, preset="sycamore_2022", at=(3, 5), onset=4)  # where and when
noisy = bw.add_bursts(circuit, preset="baqis_tantalum_2025", p_depol=0.1,
                      at=[(1, 1), (9, 9)], onset=[2, 10])                    # two bursts
noisy = bw.add_bursts(circuit, burst=bw.stim_burst.Burst(x=3, y=5, onset=4, length=2, tau=10, p_depol=0.05))
```

It returns a new `stim.Circuit`. Your circuit is not changed, and its noise stays as it is. Each round,
every qubit near the impact gets extra depolarising (relaxation) and Z (frequency-shift) errors, and
measurements get extra flips. These decay in space and time as the preset says.

**What the circuit needs.** It needs `QUBIT_COORDS` on the qubits it uses. Stim's generated surface codes
have them. Stim's generated repetition codes do not, so use `bw.with_line_coords(circuit)`, which puts
qubit `q` at `(q, 0)`. Rounds are read from the detectors' time coordinate (the last one, as Stim writes
it). For a circuit without that, pass `ticks_per_round=`.

**Units.** Presets are measured in seconds and millimetres. Your circuit is in rounds and coordinate
units. `add_bursts` converts between them using:

- `cycle_time_s`: the length of one QEC round (default 1 µs);
- `pitch_mm`: the distance between neighbouring qubits on the chip (default: the preset's own pitch, or
  1 mm if it has none);
- the coordinate distance between neighbouring qubits, which it reads from your circuit (√2 in Stim's
  rotated surface code, 1 in a chain). Pass `mm_per_unit=` to set the scale yourself.

`bw.preset_burst(circuit, preset, ...)` returns the converted `Burst` without adding it, and
`bw.drop_in.describe(burst, cycle_time_s)` says what it means in rounds and units.

### Presets

`breakwater presets` (or `bw.burst_presets.table()`) lists them all with their sources.

| preset | from | strength included? |
|---|---|---|
| `sycamore_2022` | McEwen et al., Nat. Phys. 2022: chip-wide T1 collapse, 25 ms | yes (T1 15 → 1 µs) |
| `willow_repetition_2024` | Acharya et al. 2024, as published | no: pass `p_depol` |
| `willow_repetition_2024_fit` | Breakwater's refit of the public Willow archive ([details](WILLOW_2024.md)) | no: pass `p_depol` |
| `gap_engineered_phase_2025` | Kurilovich et al. 2025: 2 MHz shifts for 1 ms | yes, given `idle_time_s` |
| `baqis_tantalum_2025` | Li et al., Nat. Commun. 2025: 21 µs recovery, array-wide | no: pass `p_depol` |

### Strength

Most papers report how long a burst lasts and how far it reaches, but not the error probability it adds
per qubit per round. For those presets you have to give `p_depol` (and/or `p_phase`, `p_meas`). This is
the value at the impact point at onset. If you have detection-event data from your own device, measure it
instead of guessing: [`breakwater fit-bursts`](BURSTS.md) or `breakwater hold assess` fits it.
`sycamore_2022` carries its own strength, and that strength is very large: a d = 5 patch fails about half
the time while it lasts, as Sycamore did.

## 2. `burst_matching`: PyMatching when a trigger tells you where and when

```python
matcher = bw.burst_matching(circuit, preset="sycamore_2022", at=(3, 5), onset=4)
predictions = matcher.decode_batch(shots)
```

It returns an ordinary `pymatching.Matching`, built from your circuit's own error model with the burst's
error probabilities added to every edge it touches. A trigger is whatever tells you a burst happened:
a monitoring qubit, a muon or phonon sensor, or a jump in the detection rate. The matcher decodes as a
matcher rebuilt from `add_bursts(...).detector_error_model()` would (up to how Stim splits hyperedges).
It takes milliseconds per burst once the circuit has been analysed, which happens once per circuit and is
cached. `bw.burst_matching(circuit)` with no burst gives the plain matcher, so you can switch per shot.

Give it the circuit when you have it. A `stim.DetectorErrorModel` with detector coordinates also works, but
only approximately, because it does not record which qubit each error came from
([how close it is](DECODERS.md#without-the-circuit)).

## 3. `BurstAwareMatching`: no trigger

```python
decoder = bw.BurstAwareMatching(circuit, preset="willow_repetition_2024_fit", p_depol=0.05)
predictions = decoder.decode_batch(shots)            # same call and output as PyMatching
decoder.locate(shots[:5])                            # the burst it assumed for each shot, or None
```

You give it the kind of burst to expect (a preset, or `burst=` a `Burst` template). It never learns where
or when a burst hit. For each shot it compares candidate bursts (the template moved over the chip and
through the rounds) with the burst-free model. If the evidence is strong enough, it decodes with the best
candidate's reweighted matcher. Otherwise it uses plain PyMatching. The threshold is calibrated on simulated
burst-free shots, so that at most `quiet_switch_rate` (default 0.01%, or 1 in 10,000) of them leave plain matching.

`decode`, `decode_batch` (including `bit_packed_shots` and `bit_packed_predictions`), `num_detectors` and
`num_observables` behave as in PyMatching. `.quiet` is the plain `pymatching.Matching`.

## 4. In `sinter.collect`

`stim_burst.sinter_tasks` makes three tasks per burst: D0 (burst-blind PyMatching), E (Breakwater, no
trigger) and F (PyMatching told the burst). `sinter_decoders.decoders` registers E as a custom decoder.

```python
import sinter
from breakwater_qec import sinter_decoders
from breakwater_qec.stim_burst import sinter_tasks

template = bw.preset_burst(circuit, "willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)
bursts = [bw.preset_burst(circuit, "willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6,
                          at=xy, onset=0) for xy in [(3, 3), (7, 7), (11, 3)]]
stats = sinter.collect(
    tasks=sinter_tasks(circuit, bursts, decoders=("D0", "E", "F")),
    decoders=["pymatching-correlated"],
    custom_decoders=sinter_decoders.decoders(template, [circuit]),
    num_workers=4,
    max_shots=100_000,
)
```

sinter starts worker processes, so in a script put this under `if __name__ == "__main__":`. Use sinter
1.16 or later: sinter 1.15's `collect` fails on NumPy 2.4 and later.

## Circuits matching cannot decode

Matching needs every error to split into pieces with one or two detectors. Color codes and most qLDPC codes
do not satisfy this. `burst_matching`, `BurstAwareMatching` and every other matcher Breakwater builds raise
`bw.UnmatchableModelError` for them and say how much error probability would have been ignored. Versions up
to 0.13 returned a matcher that silently ignored those errors. `add_bursts` works on these circuits, and
`bw.BurstAwareDecoder(circuit, decoder="tesseract")` or `decoder="bposd"` decodes them
([DECODERS.md](DECODERS.md)). Pass `on_unmatchable="warn"` or `"ignore"` only if you want the approximate
matcher anyway.

## What it does not do (yet)

- Protected qubits (`Burst.protected`) on a detector error model alone, which has no qubits.
- Reweighted matchers for Pauli-product measurements (`MPP`) with readout flips (`p_meas`). `add_bursts`
  supports them; for `burst_matching` and `BurstAwareMatching` use `p_meas=0`.
