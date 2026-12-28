# Quickstart

**Does burst-aware decoding help your circuit?** Install, then ask:

```bash
pip install "breakwater-qec[open]"
breakwater evaluate my_circuit.stim
```

```text
simulated burst              PyMatching (correlated)   Breakwater                difference
---------------------------------------------------------------------------------------------------------
strong, fades within a shot  1.85% (1.67%-2.05%)       1.02% (0.89%-1.17%)       1.8 times fewer failures
weaker, outlasts a shot      11.38% (10.95%-11.83%)    6.84% (6.50%-7.20%)       1.7 times fewer failures
strong, all through a round  2.25% (2.05%-2.47%)       1.74% (1.56%-1.93%)       1.3 times fewer failures
no burst                     0.01% (0.00%-0.03%)       0.01% (0.00%-0.03%)       not resolved
```

That is a distance-7 surface code with 21 rounds, and takes under a minute. There is nothing to configure. If
bursts would not be decoded any better on your circuit, it says so.

No circuit at hand? Make one with Stim:

```python
import stim

stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=15,
                       after_clifford_depolarization=1e-3,
                       before_measure_flip_probability=1e-3).to_file("my_circuit.stim")
```

## Use it in your code

If you use PyMatching, change one line:

```python
import breakwater_qec as bw

matcher = pymatching.Matching.from_detector_error_model(dem)     # before
matcher = bw.BurstAwareDecoder(circuit)                          # after

predictions = matcher.decode_batch(shots)                        # the same
```

It looks for bursts of different sizes and lengths at once, and decodes with a burst model only when a shot
gives strong evidence for one. On other shots it is PyMatching's correlated matching. `matcher.locate(shots)`
says where and when it thinks each burst hit.

## Use it with your tools

| You have | Do this |
|---|---|
| A `stim.Circuit`, or a `.stim` file | `bw.BurstAwareDecoder(circuit)` or `bw.BurstAwareDecoder("circuit.stim")` |
| Only a `stim.DetectorErrorModel`, or a `.dem` file | `bw.BurstAwareDecoder(dem)`. Approximate; detectors need coordinates |
| A color code or a qLDPC code | The same call. It uses Tesseract or BP+OSD: `pip install "breakwater-qec[tesseract]"` or `[bposd]` |
| `sinter.collect` | `custom_decoders=bw.sinter_decoders.decoders()`, `decoders=["breakwater-burst-aware"]` |
| The `sinter` command line | `--custom_decoders_module_function "breakwater_qec.sinter_decoders:decoders" --decoders breakwater-burst-aware` |
| A Deltakit circuit | `bw.BurstAwareDecoder(deltakit_circuit)`, once it has noise |
| Your own decoder | `bw.BurstAwareDecoder(circuit, decoder=make_decoder)`, where `make_decoder(dem)` returns an object with `decode_batch` |
| A sensor that says where and when a burst hit | `bw.burst_matching(circuit, preset="willow", p_depol=0.05, at=(3, 3), onset=4)` |
| Rounds arriving one at a time | `breakwater_qec.windowed.WindowedDecoder(circuit)` |
| Recorded shots with known logical outcomes | [`breakwater trial`](TRIAL.md) |

With sinter, give each task the burst-free error model, `sinter.Task(circuit=noisy, detector_error_model=quiet)`.
Otherwise sinter shows every decoder the burst.

## Simulate a burst

```python
noisy = bw.add_bursts(circuit, preset="willow", p_depol=0.05)    # a new stim.Circuit
noisy = bw.add_bursts(circuit, burst=bw.Burst(x=5, y=5, onset=3, length=2.5, tau=10, p_depol=0.1))
print(bw.presets())                                              # published bursts, with sources
```

Positions are in your circuit's coordinates and times are in rounds. Most papers do not report how strong a
burst is per qubit, so a simulation asks you for `p_depol`.

## Get more out of it

- **Can you spare the time?** `bw.BurstAwareDecoder(circuit, recheck="tesseract")` decodes the few shots matching is
  unsure of again. At d = 5 that removed 18% of the failures under a burst and about half of those without one, at
  about ten times the time per ordinary shot. Needs `pip install "breakwater-qec[tesseract]"`.
  [Numbers](DECODERS.md#recheck).
- **Are your shots consecutive, from a device?** Use `bw.StreamDecoder(circuit)`, which carries the evidence
  for a burst from one shot to the next. [Numbers](DECODERS.md#memory-across-shots-streamdecoder).
- **Know what kind of burst to expect?** Say so: `bw.BurstAwareDecoder(circuit, preset="willow")` or `burst=...`.
- **Do most of your shots contain a burst**, as in a burst simulation? Add `quiet_switch_rate=0.02`. It fixes more
  burst shots and breaks more ordinary ones, so do not use it on a device where bursts are rare.
  [What false alarms cost](DECODERS.md#false-alarms).

## When it will not help

- Weak bursts: no measurable gain.
- Color codes: burst awareness adds little to Tesseract, which already does well.
- Bursts so strong that the patch is lost whatever the decoder does.

[How the decoders compare](DECODERS.md) has the numbers. Everything here is simulation: none of it has been
validated on hardware yet.

## Common messages

| Message | What to do |
|---|---|
| `the circuit has no QUBIT_COORDS` | For a chain in index order, `bw.with_line_coords(circuit)`. Otherwise add `QUBIT_COORDS`, or pass the error model instead |
| `this circuit has no noise` | Add your background noise; bursts come on top of it |
| `matching cannot represent this circuit's error model` | You asked for matching on a color or qLDPC code. Leave out `decoder=` |

Something else? [Open an issue](https://github.com/Noro-Official/breakwater/issues). A confusing message is a bug.
