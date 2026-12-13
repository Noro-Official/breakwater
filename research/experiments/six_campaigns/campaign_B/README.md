# Campaign B — decoder weight-table prototype

## Micro Blossom RTL feasibility check

I inspected the public Micro Blossom source at revision `a3530d9e58ff790dafc93d56c9a2769ceac84731` (local clone). The source advertises a `dynamicWeights` generator option, but the current RTL does not provide a usable run-time edge-weight update path:

- `modules/Edge.scala` initializes each non-hard-coded weight register from the graph. Its edge-state writeback code is commented out, preceded by `TODO: dynamically update edge weights`. Context-memory mode has a synchronous read but no write port in this edge module.
- `Architecture.scala` documents `LoadWeightsExternal` as a reserved extended instruction, and the CPU crate has a constructor for that opcode. The RTL instruction decoder exposes `isLoadDefectsExternal` but no corresponding load-weights predicate or handling path.
- `MicroBlossomBus.scala` maps the generator's `dynamicWeights` option to `hardCodeWeights = false`; the option changes how weights are stored, but does not itself add an external writer.

The Fusion Blossom result below is a software integration result; it cannot be translated into a Micro Blossom hardware measurement on this revision. A follow-up RTL prototype could add sequential MMIO writes to weight registers or preloaded event/location/age table banks with an active-table selector. Either path needs atomic switch semantics, timing/bandwidth accounting, and RTL synthesis on the intended FPGA. No Micro Blossom RTL was modified or synthesized in this campaign cut.

## Fusion Blossom software comparison

The earlier model-only resource estimate is now paired with a native Fusion Blossom software run. I installed the published Windows wheel for `fusion-blossom==0.2.13` into an isolated scratch target; the benchmark script uses the public API's per-shot `SyndromePattern(dynamic_weights=...)` support. The package has a prebuilt Windows x86-64 wheel on [PyPI](https://pypi.org/project/fusion-blossom/).

For each distance, 5,000 identical Stim shots were decoded four ways: quiet fixed weights; high-resolution event-informed weights; the exact 16-bit precomputed event table; and a 16-bit table selected from a location estimate shifted by one grid step and an onset estimate delayed by four rounds. This was one strong synthetic burst profile, with model probabilities fitted to the simulator configuration, not PAEMS or Willow measurements.

| distance | quiet failures | event-informed | exact 16-bit table | shifted/late table | total sparse bank storage |
|---:|---:|---:|---:|---:|---:|
| 3 | 742 / 5,000 (14.84%) | 716 (14.32%) | 716 (14.32%) | 751 (15.02%) | 20,532 B |
| 5 | 204 / 5,000 (4.08%) | 159 (3.18%) | 159 (3.18%) | 212 (4.24%) | 93,180 B |
| 7 | 26 / 5,000 (0.52%) | 20 (0.40%) | 20 (0.40%) | 27 (0.54%) | 196,080 B |

Paired 95% bootstrap intervals for quiet minus high-resolution event-informed failure rate were `[-0.32, 1.38]` percentage points at d=3, `[0.46, 1.36]` at d=5, and `[-0.04, 0.28]` at d=7. Exact 16-bit and 18-bit predictions agreed on all sampled shots at all three distances. The shifted/late estimate increased failures by 1.06 percentage points at d=5 (paired interval `[0.56, 1.54]` points); the d=3 and d=7 intervals include zero. Each interval is shot-level for one fixed synthetic burst profile, so it does not measure variation across event families.

For d=7, the 48-table bank stores 11,756 base bytes plus 184,324 sparse delta bytes, 196,080 bytes total. Dense 16-bit tables would use 576,044 bytes. The exact event table changed 1,067 of 5,878 edge weights (18.2%). Local software decode times were roughly 0.35 ms per shot for quiet weights and 0.54–0.57 ms for event-aware decoding at d=7 in this run. Treat these as exploratory wall-clock timings; they are not hardware measurements and include per-shot solver overhead.

Reproduce from the workspace with a Python environment containing Stim, NumPy, SciPy, the Breakwater checkout, and `fusion-blossom==0.2.13`:

```powershell
python -m pip install fusion-blossom==0.2.13
python fusion_blossom_burst_benchmark.py --breakwater-src <probe-track>/src --out fusion_blossom_burst_d7.json --distance 7 --rounds 25 --shots 5000 --bits 16
```

The script can also use an isolated package target via `--fusion-python <target-dir>`. Detailed results and the paired bootstrap contrasts are in [d3](fusion_blossom_burst_d3.json), [d5](fusion_blossom_burst_d5.json), and [d7](fusion_blossom_burst_d7.json). This shows the reference path can pass precomputed weight deltas into Fusion Blossom and that 16-bit precision preserved these predictions. It does not estimate the Micro Blossom RTL register budget or prove hardware throughput; the source inspection above identifies the missing update path, and a hardware prototype still needs an interface and timing model.

## Model and storage profile

The hardware-independent `weight_table_bank.py` emits sparse `(edge_index, integer_weight)` updates, estimates dense and sparse storage, and constructs Fusion Blossom's `SyndromePattern(dynamic_weights=...)` object. It keeps the matching graph fixed and changes only per-shot edge weights.

I profiled 48 tables (a 4×4 location grid at burst ages 0, 4 and 8 rounds) on generated rotated surface-code X memories at d = 3 (12 rounds) and d = 7 (25 rounds), using a reproducible synthetic burst template. For d = 7, 5,878 edges and 16-bit weights, the packed sparse-delta estimate is 196,080 bytes total (base plus 48 tables), versus 576,044 bytes for dense tables; about 18.0% of edge weights change per table. Mean absolute edge-probability quantization error is 1.55×10⁻⁷. On a 3×3 localization-error and three-age-delay sweep, a one-grid-step location error gave 0.0010–0.00174 mean absolute edge-probability error; a four-round age-estimate delay raised the worst case to 0.00217. These are model sensitivities, not hardware timing or experimental-data results.

Reproduce the profile:

```powershell
python profile_decoder.py --breakwater-src <probe-track>/src --out d7_profile.json --distance 7 --rounds 25 --grid 4
```

See the [resource summary](resource_summary.csv) and [storage figure](weight_storage_profile.png). Micro Blossom RTL register loading still needs an implemented update path and a target timing model.
