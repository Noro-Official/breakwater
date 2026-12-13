"""Profile a quantized burst-weight bank on a generated surface-code circuit.

This is a reproducible engineering measurement of the Breakwater edge-probability
model and table encoding. It does not benchmark Fusion Blossom hardware timing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from weight_table_bank import WeightTableBank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--breakwater-src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--distance", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--grid", type=int, default=4, help="number of candidate event centers per axis")
    ap.add_argument("--ages", default="0,4,8", help="comma-separated burst ages represented by tables")
    args = ap.parse_args()
    sys.path.insert(0, str(args.breakwater_src.resolve()))

    import stim
    from breakwater_qec.burst_reweight import BurstModel
    from breakwater_qec.stim_burst import Burst

    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=args.distance, rounds=args.rounds,
        after_clifford_depolarization=1e-3, before_round_data_depolarization=1e-3,
        before_measure_flip_probability=1e-3, after_reset_flip_probability=1e-3,
    )
    model = BurstModel(circuit)
    xy = np.asarray(list(circuit.get_final_qubit_coordinates().values()), float)
    lo, hi = xy[:, :2].min(axis=0), xy[:, :2].max(axis=0)
    gx = np.linspace(lo[0], hi[0], args.grid)
    gy = np.linspace(lo[1], hi[1], args.grid)
    ages = [float(v) for v in args.ages.split(",") if v.strip()]
    scenarios = []
    for ix, x in enumerate(gx):
        for iy, y in enumerate(gy):
            for age in ages:
                burst = Burst(x=float(x), y=float(y), onset=age, duration=8,
                          length=2.0, tau=5.0, p_depol=0.12,
                          p_phase=0.04, p_meas=0.04)
                scenarios.append({
                    "name": f"x{ix}_y{iy}_t{age:g}",
                    "features": {"x": float(x), "y": float(y), "onset": age,
                                 "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04},
                    "probabilities": model.edge_probabilities(burst),
                })
    base = model.edge_probabilities(None)
    records = []
    selection_sweep = []
    true_x, true_y, true_age = float(gx[len(gx) // 2 - 1]), float(gy[len(gy) // 2 - 1]), ages[len(ages) // 2]
    localization_step_x = float(np.median(np.diff(gx))) if len(gx) > 1 else 1.0
    localization_step_y = float(np.median(np.diff(gy))) if len(gy) > 1 else 1.0
    reference = Burst(x=true_x, y=true_y, onset=true_age, duration=8,
                      length=2.0, tau=5.0, p_depol=0.12, p_phase=0.04, p_meas=0.04)
    true_p = model.edge_probabilities(reference)
    for bits in (8, 12, 16, 24):
        bank = WeightTableBank(base, scenarios, weight_bits=bits)
        report = bank.storage_report()
        reports = list(report["quantization_error_by_table"].values())
        records.append({
            **report,
            "mean_abs_log_weight_error_over_tables": float(np.mean([r["mean_abs_log_weight"] for r in reports])),
            "p95_abs_log_weight_error_over_tables": float(np.quantile([r["p95_abs_log_weight"] for r in reports], 0.95)),
            "max_abs_log_weight_error_over_tables": float(np.max([r["max_abs_log_weight"] for r in reports])),
            "mean_abs_probability_error_over_tables": float(np.mean([r["mean_abs_probability"] for r in reports])),
        })
        # Isolate table-selection errors around one exact grid point. Positive
        # age delay means the estimated burst onset is later than its true age.
        for dx in (-localization_step_x, 0.0, localization_step_x):
            for dy in (-localization_step_y, 0.0, localization_step_y):
                for delay in (0.0, 2.0, 4.0):
                    obs = {"x": true_x + dx, "y": true_y + dy, "onset": true_age + delay,
                           "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04}
                    chosen = bank.nearest_table(obs, {"x": localization_step_x,
                                                      "y": localization_step_y, "onset": 4.0,
                                                      "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04})
                    table = bank.tables[chosen]
                    q_weight = table.codes.astype(float) * bank.max_weight / bank.max_code
                    q_p = 1.0 / (1.0 + np.exp(np.clip(q_weight, 0.0, 700.0)))
                    selection_sweep.append({
                        "weight_bits": bits,
                        "localization_dx": dx, "localization_dy": dy, "age_estimate_delay": delay,
                        "localization_error_steps": [dx / localization_step_x, dy / localization_step_y],
                        "observation_features": obs,
                        "selected_table": chosen,
                        "mean_abs_edge_probability_error": float(np.mean(np.abs(q_p - true_p))),
                        "p95_abs_edge_probability_error": float(np.quantile(np.abs(q_p - true_p), 0.95)),
                    })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment": "generated rotated surface-code X memory, static event-location table bank",
        "circuit": {"distance": args.distance, "rounds": args.rounds,
                    "num_qubits": circuit.num_qubits, "num_detectors": circuit.num_detectors,
                    "num_observables": circuit.num_observables},
        "burst_template": {"duration_rounds": 8, "tau_rounds": 5.0, "length_coordinate_units": 2.0,
                           "p_depol": 0.12, "p_phase": 0.04, "p_meas": 0.04},
        "weight_tables": len(scenarios),
        "represented_burst_ages_rounds": ages,
        "edge_count": model.n_edges,
        "grid_centers": {"x": gx.tolist(), "y": gy.tolist()},
        "profiles": records,
        "selection_error_sweep": selection_sweep,
        "limits": [
            "Synthetic circuit and burst parameters; not fitted to PAEMS or Willow raw data.",
            "Storage estimates exclude selector metadata, framing, ECC, routing and clocking.",
            "No Fusion Blossom or Micro Blossom decode timing was measured.",
        ],
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
