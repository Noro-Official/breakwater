# HAL-RISE Campaign A checkpoint

| Stage | Status | Where to look |
| --- | --- | --- |
| Interoperability and rerouting pilot | The runnable demo exports HAL layouts and compares original and refined placements under a common complexity cap. | [Demo](../../../examples/hal_rise/README.md) and [pilot sweep](pilot-reroute-sweep.md) |
| Held-out static benchmark | All 150 original and 150 refined layouts routed. At the 2% complexity cap, the selected refinement reduced static uncorrectable area from 45.96 to 0.74 mm². The same layouts won on the finer grid. | [Benchmark](../heldout_2444.md) and [raw layouts and scores](../heldout_2444_seeds10-39.tar.gz) |
| Held-out circuit validation | Completed for one layout pair. Under the primary persistent Gaussian model and ordinary decoding, the refinement changed failures by +0.446 percentage points, with a paired 95% interval of [−0.696, +1.605]. Hard-disk results changed sign with burst information. | [Circuit report](../circuit_2444.md), [per-event counts](../circuit_2444_events.json.gz), [inputs](../../../research/experiments/hal_rise/circuit_2444), and [simulator](../../../research/experiments/hal_rise/validate_circuit.py) |
| Working runs and audits | Archived baseline exports, reroute pilot data, smoke results, early and interrupted run logs, numerical routing metrics, and analysis, plotting, packaging, and verification scripts. | [Working archive](working-artifacts.tar.gz), [manifest](working-artifacts-manifest.txt), [routing metrics](routing-metrics.tar.gz), and [checksums](working-artifacts.sha256) |

## Open questions

- The primary circuit comparison leaves the benefit of the selected refinement under persistent bursts and ordinary decoding unresolved.
- The circuit benchmark covers one code and layout pair. Transfer across additional layout pairs and codes remains untested.
- Background-only failure was 16.38% under this extraction schedule and decoder. The result's sensitivity to a quieter circuit or stronger decoder remains open.
- The circuit holds gate order, timing, and quiet fault probabilities fixed across layouts. Route-dependent timing and hardware-calibrated disturbance models remain open.

## Working archives

The working archive preserves the original scratch paths. To rerun the original audit scripts, extract the two working archives into a scratch directory, extract the held-out data archive under `campaign-a-heldout/`, and place the repository checkout at `breakwater/` relative to the scratch directory. The circuit audit also expects the four circuit input JSONs from `research/experiments/hal_rise/circuit_2444/` under `circuit-validation/` and the decompressed circuit counts at `circuit-validation/heldout_circuit_result.json`. Use the environment recorded in the reports and set `PYTHONPATH=breakwater/src` if Breakwater is running directly from its source tree.

Archived smoke outputs, interrupted run logs, and early pilot results record development history. The two held-out reports identify the data used for each reported comparison. HAL routing renders, serialized routing intermediates, installed dependencies, and Python caches were omitted from this checkpoint.
