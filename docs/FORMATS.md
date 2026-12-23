# File formats

Breakwater reads and writes a few small formats. All are plain NumPy `.npz` or JSON, so other tools can
produce them.

## Event bank (`.npz`)

A stratified sample of impact events. One row per event.

| field | shape | meaning |
|---|---|---|
| `stratum` | (n,) int | stratum of each event (0 = highest dose) |
| `pool_counts` | (H,) int | size of each stratum in the pool the events were drawn from; population weights are proportional to it |
| `xy` | (n, 2) float | impact position, mm |
| `energy_keV` | (n,) float | deposited energy |
| `u_onset` | (n,) float | uniform draw that sets the burst's onset round |
| `pool_index`, `dose` | (n,) | index in the pool and total delivered dose (informational) |
| `x0_fp<s>` | (n, sites) float | delivered dose per site at footprint scale s |

Only `stratum` and `pool_counts` are required by the statistics (`EventBank.from_npz`); results name the
file by its SHA-256.

## Task results (block JSON)

Written by `breakwater research m3/m4 blocks`, one file per block: `{"rows": [...], "seconds": ...}`. Each row is
one (layout, event, basis) task:

```json
{"arm": "typed", "e": 17, "mode": "Z", "shots": 4096, "onset": 23,
 "hist": {"D0": [4090, 4, 0, 2], "F": [4093, 2, 0, 1]},
 "joint": {"D0|F": [4089, 4, 1, 2]}, "sec": 1.1}
```

`hist[decoder]` is a four-bin histogram over shots: bin 0 = no error; bits 0 and 1 mark the two tracked
outcomes (for the chain: any output wrong, and a reported parity wrong). `joint` holds, for a pair of
decoders that decoded the same shots, counts of [both right, only the first wrong, only the second wrong,
both wrong]; it is optional and enables paired decoder contrasts. Duplicate tasks and histograms that do
not sum to `shots` are rejected on load.

The archived PACER studies use their own block files; `TaskTable.from_pacer_blocks`, `from_count_csv` and
`from_population_export` read them.

## Quiet baseline (`quiet.json`)

`{"Z": {"fails": f, "shots": n, ...}, "X": {...}}`: burst-free failures under the background decoder.

## Operation annotation (`Operation.to_json`)

A stabilizer-level lattice-surgery operation for static exposure maps:

```json
{"name": "cnot_d9", "distance": 9, "approximations": [],
 "sites": [{"id": 0, "xy": [1, 1], "role": "data", "region": "A", "merge_only": false}, ...],
 "tables": {"sep": {"<ancilla id>": {"type": "Z", "support": [0, 1, 9, 10]}}, ...},
 "rounds": ["sep", "sep", "zz", ...],
 "merges": [{"name": "zz", "table": "zz", "measured_type": "Z", "rounds": [12, 21]}]}
```

`Operation.from_json` validates it: ancilla roles match their check types, checks touch only data qubits,
every round names a table, and every merge's rounds use its table.

## Placed code (`breakwater.placed_code/1`)

A CSS code with a physical position for every qubit, for HAL-RISE:

```json
{"format": "breakwater.placed_code/1", "name": "...", "n": 24,
 "hx": [[0, 3, 7], ...], "hz": [[1, 2, 9], ...],
 "data_xy": [[x, y], ...], "xcheck_xy": [...], "zcheck_xy": [...],
 "hardware": {"hardware_complexity": 1.85, ...}, "provenance": {...}}
```

Rows of `hx` and `hz` list the data qubits each check touches. Positions are in the producer's units;
`PlacedCode.positions_mm` converts them by a declared rule. Loading checks that Hx and Hz commute.

## Protocols

Frozen campaign protocols live in `packages/breakwater-pacer/src/breakwater_pacer/protocols/`. A protocol is committed before any of
its data exist; any later change is listed in its `amendments` with the date and whether data existed.

## Evidence certificate (`breakwater-certificate/1`)

`breakwater certify FOLDER --kind open_model|m3` writes `FOLDER/certificate.json`. `breakwater check FOLDER`
checks it, and `--recompute` also re-runs the analysis. Fields:

| field | meaning |
|---|---|
| `files` | every covered file: relative `path`, `sha256`, `bytes`, sorted by path |
| `chain_root` | the hash chain over `files`: each link is SHA-256 of the previous link, the path and the file hash; the first link is SHA-256 of the format string |
| `protocol` | the frozen protocol file and its SHA-256 (M3), or null |
| `software` | package version and git commit |
| `result_file`, `result_digest` | the result file and the SHA-256 of its canonical JSON (keys sorted, every number rounded to 10 significant digits) |
| `certificate_digest` | the same canonical digest over all other fields, so an edited certificate is detected |

For M3 the certificate covers the event bank and `m3/m3/` (quiet baseline, blocks, result). For the open model
it covers the whole run folder. A certificate shows that the published result follows from the published
inputs under the published protocol. It does not show the simulations were run honestly.
