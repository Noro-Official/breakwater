# Bursts in qubit-array monitoring data

Most burst measurements so far were made before any error correction ran. A group repeats a cheap
measurement on every qubit of an array and looks for rounds in which many qubits err together. Some also
put a muon or gamma detector next to the chip. Examples are the charge-parity and bit-flip monitoring of
[Li et al. 2025](https://arxiv.org/abs/2402.04245) on a 31-qubit tantalum array, and the
whole-chip T1 monitoring of [McEwen et al. 2022](https://arxiv.org/abs/2104.05219).

`breakwater_qec.monitoring` reads that kind of record. It turns it into a burst catalogue in physical units,
and from the catalogue into a preset or a burst for any Stim circuit. Detection events from a QEC
experiment go to [`burst_fit`](BURSTS.md#fitting-bursts-to-data-burst_fit) instead.

## Try it

```bash
breakwater monitor --synthetic --cycle-time-us 1          # a synthetic record shaped like Li et al. 2025
breakwater monitor run.npz --sensors muon.txt --out catalogue/
```

```python
from breakwater_qec import monitoring

rec = monitoring.load("run.npz", sensors="muon.txt")     # or monitoring.MonitoringRecord(flips, 5.6e-6, coords)
cat = monitoring.find(rec)
print(cat.report())                                       # rate, recovery time, footprint, sensor coincidence
preset = cat.to_preset(name="my_chip_2026")               # a PhysicalBurst, like the published presets
burst = cat.to_burst(cycle_time_s=1e-6, mm_per_unit=0.5, x=4, y=4, onset=10)   # into a circuit's units
```

## Input

| what | how |
|---|---|
| errors | `flips`: rounds × qubits, 1 when the qubit erred in that round |
| or raw outcomes | `outcomes` with `mode="level"` (a 1 is an error, as in bit-flip monitoring from \|0⟩) or `mode="change"` (a change from the previous round is an error, as in charge-parity jumps) |
| round time | `round_time_s` (5.6 µs in Li et al.) |
| qubit positions | `coords_mm`: qubits × 2, optional; needed for centroids and extent |
| particle detector | `sensor_times_s`: times in seconds from the start of round 0, optional |

A `.npz` can hold all of these. A `.npy`, `.csv` or `.txt` 0/1 matrix works too, with `--round-time-us`,
`--coords` and `--sensors` given separately.

## What it measures

1. **Bursts.** The number of qubits in error per round is compared with its quiet level. A burst is a run
   of rounds whose 3-round mean stays 6 standard errors above quiet for 3 rounds. This is the same rule
   as `breakwater hold assess`.
2. **Recovery time.** The excess of qubits in error after each peak is fitted with an exponential. The
   pooled fit aligns all bursts at their peaks. That's the number to use when recovery lasts only a few
   monitoring rounds (21 µs is under 4 rounds of 5.6 µs).
3. **Footprint.** A qubit counts as raised when its errors inside the burst exceed its own quiet rate by 3
   Poisson standard deviations. With coordinates, the excess-weighted centroid is reported, and so is an
   exponential decay length fitted to excess against distance. When a burst shows no fall-off across the
   array, the extent is a lower bound set by the array's size, and the catalogue says so.
4. **Strength.** This is the peak excess error probability per raised qubit and monitoring round.
   `flip_per_cycle` converts it to a QEC cycle through a constant rate, and `to_burst` takes
   p_depol = 1.5 × that flip probability (a bit flip as the X part of a depolarising error). This is a
   first-order conversion, and it is labelled as one.
5. **Sensor coincidence.** Each burst is matched to the nearest detector time within 100 µs of its onset.
   The fraction comes with a Wilson interval, next to the number of coincidences expected by chance from
   the detector's own rate.

On the synthetic record (30 qubits at 1 mm, 21 µs recovery, 5.6 µs rounds) the pooled recovery time comes
back within about 10% and the raised-qubit peak strength within about 15%. `tests/test_monitoring.py`
checks both.

## From a catalogue to the rest of Breakwater

- `cat.to_preset()` gives a `PhysicalBurst`, which you can use anywhere a published preset goes.
- `cat.to_burst(...)` gives a `stim_burst.Burst` for a circuit, for `failure_rates`, `bw.burst_failure` or
  the benchmark.
- `breakwater hold assess --events counts.npz --detectors-per-round N` takes per-round counts of qubits in
  error (`rec.counts()`), saved as an `.npz` with `counts`. It says whether holding a lattice-surgery merge
  would help against bursts like yours.
- The sensor-coincident fraction is the hit rate of an external trigger. `HoldScheduler.decide` takes
  such a flag ([HOLD.md](HOLD.md)), and a trigger that misses most bursts keeps only part of the hold's
  benefit.

## Limits

- The catalogue describes the record. A different qubit type, film or sweet spot can have different
  recovery and strength.
- Monitoring rounds are longer than QEC cycles. Recovery much shorter than three rounds is not resolved,
  and strength is converted to a cycle at first order.
- Spatial extent is limited by the array. Li et al.'s bursts cover most of the 31 monitored qubits, so
  only a lower bound is available.

The published numbers from Li et al. are the `baqis_tantalum_2025` preset (`breakwater presets`).
