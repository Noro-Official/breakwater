"""Compare fixed and burst-updated Fusion Blossom weights on paired Stim shots.

The experiment uses a public, generated rotated surface-code X-memory circuit and
Breakwater's synthetic burst model. It measures logical predictions on the same
sampled shots for quiet weights, high-precision burst weights, an exact 16-bit
table, and a deliberately mislocalized/late 16-bit table. It is a software
reference result, not a Micro Blossom hardware or experimental-data result.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


def codes_for(probabilities: np.ndarray, bits: int, max_weight: float) -> np.ndarray:
    weights = np.log((1 - probabilities) / probabilities)
    max_code = (1 << bits) - 2
    return (2 * np.rint(np.clip(weights, 0, max_weight) * max_code / max_weight / 2)).astype(np.uint64)


def graph_edges(model, codes: np.ndarray) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Export Breakwater's fixed edge order as a Fusion Blossom graph and logical masks."""
    h = model.edges.H.tocsc()
    o = model.edges.O.tocsc()
    edges: list[tuple[int, int, int, int]] = []
    fault_masks = np.zeros(model.n_edges, dtype=np.uint64)
    for edge in range(model.n_edges):
        a, b = h.indptr[edge], h.indptr[edge + 1]
        detectors = h.indices[a:b]
        if len(detectors) == 1:
            u, v = int(detectors[0]), model.num_detectors
        elif len(detectors) == 2:
            u, v = sorted(map(int, detectors))
        else:
            raise ValueError(f"edge {edge} has {len(detectors)} detectors; expected one or two")
        oa, ob = o.indptr[edge], o.indptr[edge + 1]
        fault_masks[edge] = sum(1 << int(k) for k in o.indices[oa:ob])
        edges.append((u, v, int(codes[edge])))
    return edges, fault_masks


def decode_fb(fb, model, base_codes: np.ndarray, dynamic_updates: list[tuple[int, int]],
              detections: np.ndarray, observables: np.ndarray) -> dict:
    num_shots = len(detections)
    graph, fault_masks = graph_edges(model, base_codes)
    initializer = fb.SolverInitializer(model.num_detectors + 1, graph, [model.num_detectors])
    solver = fb.SolverSerial(initializer)
    predictions = np.zeros_like(observables, dtype=np.uint8)
    started = time.perf_counter()
    for shot in range(num_shots):
        pattern = fb.SyndromePattern(
            syndrome_vertices=np.flatnonzero(detections[shot]).astype(int).tolist(),
            dynamic_weights=dynamic_updates,
        )
        solver.solve(pattern)
        subgraph = np.asarray(solver.subgraph(), dtype=np.int64)
        predicted_mask = int(np.bitwise_xor.reduce(fault_masks[subgraph])) if len(subgraph) else 0
        for observable in range(observables.shape[1]):
            predictions[shot, observable] = (predicted_mask >> observable) & 1
        solver.clear()
    elapsed = time.perf_counter() - started
    failures = (predictions != observables).any(axis=1)
    return {
        "shots": num_shots,
        "logical_failures": int(failures.sum()),
        "logical_failure_rate": float(failures.mean()),
        "decode_elapsed_seconds": elapsed,
        "decode_microseconds_per_shot": elapsed * 1e6 / num_shots,
        "_failure_mask": failures,
    }


def wilson_interval(failures: int, shots: int) -> tuple[float, float]:
    if shots == 0:
        return (math.nan, math.nan)
    z = 1.959963984540054
    p = failures / shots
    denom = 1 + z * z / shots
    center = (p + z * z / (2 * shots)) / denom
    half = z * math.sqrt(p * (1 - p) / shots + z * z / (4 * shots * shots)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_difference(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    """Return risk difference a-b with a paired percentile bootstrap interval."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    delta = a.astype(float) - b.astype(float)
    rng = np.random.default_rng(seed)
    boot = np.empty(5000, dtype=float)
    for i in range(len(boot)):
        boot[i] = delta[rng.integers(0, len(delta), size=len(delta))].mean()
    return {
        "risk_difference_a_minus_b": float(delta.mean()),
        "a_fail_b_pass": int(np.sum(a & ~b)),
        "a_pass_b_fail": int(np.sum(~a & b)),
        "paired_bootstrap_95_interval": [float(x) for x in np.quantile(boot, [0.025, 0.975])],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--breakwater-src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--bits", type=int, default=16)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--ages", default="0,4,8")
    ap.add_argument("--fusion-python", type=Path, default=None,
                    help="optional directory containing an isolated fusion_blossom install")
    args = ap.parse_args()
    sys.path.insert(0, str(args.breakwater_src.resolve()))
    here = Path(__file__).resolve().parent
    vendor = args.fusion_python or (here / "vendor" / "python")
    if vendor.exists():
        sys.path.insert(0, str(vendor))

    import fusion_blossom as fb
    import stim
    from breakwater_qec.burst_reweight import BurstModel
    from breakwater_qec.stim_burst import Burst, add_burst
    from weight_table_bank import WeightTableBank

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=args.distance, rounds=args.rounds,
        after_clifford_depolarization=1e-3, before_round_data_depolarization=1e-3,
        before_measure_flip_probability=1e-3, after_reset_flip_probability=1e-3,
    )
    model = BurstModel(circuit)
    coords = np.asarray(list(circuit.get_final_qubit_coordinates().values()), dtype=float)
    lo, hi = coords[:, :2].min(axis=0), coords[:, :2].max(axis=0)
    gx = np.linspace(lo[0], hi[0], args.grid)
    gy = np.linspace(lo[1], hi[1], args.grid)
    ages = [float(v) for v in args.ages.split(",") if v.strip()]
    true_x, true_y, true_age = float(gx[len(gx) // 2 - 1]), float(gy[len(gy) // 2 - 1]), 4.0
    burst_args = {"duration": 8.0, "length": 2.0, "tau": 5.0,
                  "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04}
    true_burst = Burst(x=true_x, y=true_y, onset=true_age, **burst_args)

    scenarios = []
    for ix, x in enumerate(gx):
        for iy, y in enumerate(gy):
            for age in ages:
                burst = Burst(x=float(x), y=float(y), onset=age, **burst_args)
                scenarios.append({
                    "name": f"x{ix}_y{iy}_t{age:g}",
                    "features": {"x": float(x), "y": float(y), "onset": age,
                                 "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04},
                    "probabilities": model.edge_probabilities(burst),
                })
    base_p = model.edge_probabilities(None)
    bank = WeightTableBank(base_p, scenarios, weight_bits=args.bits)
    high_bank = WeightTableBank(base_p, scenarios, weight_bits=18, max_weight=bank.max_weight)
    true_name = f"x{len(gx) // 2 - 1}_y{len(gy) // 2 - 1}_t{true_age:g}"
    step_x = float(np.median(np.diff(gx))) if len(gx) > 1 else 1.0
    step_y = float(np.median(np.diff(gy))) if len(gy) > 1 else 1.0
    estimate = {"x": true_x + step_x, "y": true_y, "onset": true_age + 4.0,
                "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04}
    estimated_name = bank.nearest_table(estimate, {"x": step_x, "y": step_y, "onset": 4.0,
                                                   "p_depol": 0.12, "p_phase": 0.04,
                                                   "p_meas": 0.04})

    noisy = add_burst(circuit, true_burst)
    detections, observables = noisy.compile_detector_sampler(seed=args.seed).sample(
        shots=args.shots, separate_observables=True)
    base_codes16 = bank.base_codes.astype(np.uint64)
    base_codes32 = high_bank.base_codes.astype(np.uint64)
    table16 = bank.tables[true_name]
    exact_updates16 = bank.dynamic_weights(true_name)
    exact_updates32 = high_bank.dynamic_weights(true_name)
    estimated_updates16 = bank.dynamic_weights(estimated_name)

    results = {}
    results["quiet_fixed"] = decode_fb(fb, model, base_codes32, [], detections, observables)
    results["burst_oracle_high_precision"] = decode_fb(
        fb, model, base_codes32, exact_updates32, detections, observables)
    results[f"burst_table_exact_{args.bits}bit"] = decode_fb(
        fb, model, base_codes16, exact_updates16, detections, observables)
    results[f"burst_table_estimated_{args.bits}bit"] = decode_fb(
        fb, model, base_codes16, estimated_updates16, detections, observables)
    for row in results.values():
        lo_ci, hi_ci = wilson_interval(row["logical_failures"], row["shots"])
        row["wilson_95_interval"] = [lo_ci, hi_ci]
    failures = {name: row.pop("_failure_mask") for name, row in results.items()}
    comparisons = {
        "quiet_minus_high_precision_oracle": paired_difference(
            failures["quiet_fixed"], failures["burst_oracle_high_precision"], args.seed + 1),
        f"high_precision_minus_exact_{args.bits}bit_table": paired_difference(
            failures["burst_oracle_high_precision"], failures[f"burst_table_exact_{args.bits}bit"], args.seed + 2),
        f"estimated_minus_exact_{args.bits}bit_table": paired_difference(
            failures[f"burst_table_estimated_{args.bits}bit"], failures[f"burst_table_exact_{args.bits}bit"], args.seed + 3),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "experiment": "paired synthetic burst decoding using Fusion Blossom dynamic weights",
        "software": {"fusion_blossom": "0.2.13", "stim": stim.__version__},
        "circuit": {"distance": args.distance, "rounds": args.rounds,
                    "num_qubits": circuit.num_qubits, "num_detectors": circuit.num_detectors,
                    "num_observables": circuit.num_observables, "edge_count": model.n_edges},
        "random_seed": args.seed,
        "shots": args.shots,
        "burst": {"true_location": [true_x, true_y], "true_onset_round": true_age,
                  **burst_args},
        "weight_table": {"bits": args.bits, "high_precision_bits": 18,
                         "table_count": bank.table_count,
                         "exact_table": true_name, "estimated_table": estimated_name,
                         "estimated_location_offset_grid_steps": [1, 0],
                         "estimated_onset_delay_rounds": 4,
                         "changed_edges_exact": int(len(table16.changed_edges)),
                         "changed_edges_estimated": len(estimated_updates16),
                         "max_weight": bank.max_weight,
                         "storage_report": bank.storage_report()},
        "results": results,
        "paired_comparisons": comparisons,
        "limitations": [
            "Synthetic Stim circuit and synthetic Breakwater burst; no PAEMS or Willow traces used.",
            "The high-precision Fusion Blossom comparator still encodes log odds as 18-bit even integers; larger scales overflowed the decoder's internal path arithmetic on d=5.",
            "The profile-selection condition uses a deliberately offset location and delayed age estimate.",
            "Timing is a local software measurement, not a Micro Blossom RTL or FPGA measurement.",
            "Wilson intervals treat shots as independent; this simulation has one fixed burst profile.",
        ],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out.resolve()), "results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
