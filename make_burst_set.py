"""Builds the burst set: surface code memory circuits with bursts at known times and places.

There is no leakage in any of these circuits, so any leakage flag on them is a false positive.

For each case it writes the Stim circuit (circuits/), sampled detection events and logical flips (events/),
and the true burst strength on every data qubit in every round (labels/). It also writes one layout file per
distance (layout/) that maps each data qubit to its neighbouring checks.

Usage:  python make_burst_set.py --out . --shots 2000 --distances 5 7 9
Needs stim, numpy and breakwater-qec==0.13.0.
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
import stim
import breakwater_qec as bw

P = 1e-3          # background noise, same as the p = 1e-3 case in the GLADIATOR paper
ROUNDS = 60
ONSET = 20        # every burst starts here, so rounds 0-19 are quiet
STRENGTHS = [0.02, 0.05, 0.1]
# (breakwater preset, which error type the strength sets, name used in the files)
PRESETS = [
    ("baqis_tantalum_2025", "p_depol", "short"),         # decays in ~21 rounds
    ("willow_repetition_2024_fit", "p_depol", "long"),   # decays in ~500 rounds, close to constant here
    ("gap_engineered_phase_2025", "p_phase", "phase"),   # Z errors only
]


def base_circuit(d: int, p: float = P) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=ROUNDS,
        after_clifford_depolarization=p, before_measure_flip_probability=p,
        after_reset_flip_probability=p, before_round_data_depolarization=p)


def qubit_coords(c: stim.Circuit) -> dict[int, tuple[float, float]]:
    return {q: (v[0], v[1]) for q, v in c.get_final_qubit_coordinates().items()}


def layout(c: stim.Circuit, d: int) -> dict:
    """List each data qubit, its neighbouring checks, and the detector each check gives per round."""
    coords = qubit_coords(c)
    det_coords = c.get_detector_coordinates()
    by_xyt = {(round(v[0]), round(v[1]), round(v[2])): k for k, v in det_coords.items()}
    # In Stim's rotated surface code, data qubits sit at odd (x, y) and checks at even (x, y).
    data = sorted(q for q, (x, y) in coords.items() if int(x) % 2 == 1 and int(y) % 2 == 1)
    checks = {(int(x), int(y)): q for q, (x, y) in coords.items() if int(x) % 2 == 0 and int(y) % 2 == 0}
    # In a Z-basis memory only Z checks have a detector in round 0, which tells the two apart.
    basis = {}
    for (x, y) in checks:
        basis[(x, y)] = "Z" if (x, y, 0) in by_xyt else "X"
    out = {"distance": d, "rounds": ROUNDS, "onset_round": ONSET,
           "neighbour_order": ["(-1,-1)", "(+1,-1)", "(-1,+1)", "(+1,+1)"],
           "num_detectors": c.num_detectors, "data_qubits": []}
    for q in data:
        x, y = (int(v) for v in coords[q])
        nbrs = []
        for dx, dy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            key = (x + dx, y + dy)
            if key not in checks:
                nbrs.append(None)
                continue
            dets = [by_xyt.get((key[0], key[1], t)) for t in range(ROUNDS)]
            nbrs.append({"qubit": checks[key], "coords": list(key), "basis": basis[key],
                         "detector_per_round": dets})
        out["data_qubits"].append({"qubit": q, "coords": [x, y], "neighbours": nbrs})
    return out


def positions(d: int) -> dict[str, tuple[float, float]]:
    return {"centre": (d, d), "edge": (d, 1), "corner": (1, 1)}


def strength_map(burst, coords_xy: np.ndarray) -> np.ndarray:
    """Burst strength (before scaling by the peak) on each data qubit in each round, as breakwater applies it."""
    dist = np.hypot(coords_xy[:, 0] - burst.x, coords_xy[:, 1] - burst.y)
    out = np.zeros((ROUNDS, len(coords_xy)), dtype=np.float32)
    for r in range(ROUNDS):
        t = r - burst.onset
        if t < 0 or t >= burst.duration:
            continue
        out[r] = np.exp(-dist / burst.length) * math.exp(-t / burst.tau)
    return out


def write(c: stim.Circuit, name: str, out: str, shots: int, seed: int, label: dict | None, lay: dict):
    with open(os.path.join(out, "circuits", name + ".stim"), "w") as f:
        f.write(str(c))
    sampler = c.compile_detector_sampler(seed=seed)
    dets, obs = sampler.sample(shots, separate_observables=True)
    stim.write_shot_data_file(data=dets, path=os.path.join(out, "events", name + ".dets.b8"),
                              format="b8", num_detectors=c.num_detectors)
    stim.write_shot_data_file(data=obs, path=os.path.join(out, "events", name + ".obs.b8"),
                              format="b8", num_observables=c.num_observables)
    lab = {"name": name, "shots": shots, "seed": seed, "num_detectors": c.num_detectors,
           "rounds": ROUNDS, "background_p": P}
    if label is not None:
        lab.update(label)
    arrays = {}
    if label is not None and "burst" in label:
        xy = np.array([dq["coords"] for dq in lay["data_qubits"]], dtype=float)
        b = label["burst_obj"]
        s = strength_map(b, xy)
        peak = b.p_depol if b.p_depol else b.p_phase
        arrays["data_qubit_burst_prob"] = s * peak  # rounds x data qubits, in layout order
        del lab["burst_obj"]
    np.savez_compressed(os.path.join(out, "labels", name + ".npz"),
                        meta=json.dumps(lab), **arrays)
    return lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--distances", type=int, nargs="+", default=[5, 7, 9])
    a = ap.parse_args()
    for sub in ["circuits", "events", "labels", "layout"]:
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    index = []
    seed = 1000
    for d in a.distances:
        base = base_circuit(d)
        lay = layout(base, d)
        with open(os.path.join(a.out, "layout", f"d{d}.json"), "w") as f:
            json.dump(lay, f, indent=1)
        # two runs with no burst: plain background noise, and the noise doubled everywhere
        for cname, circ in [("quiet", base), ("drift2x", base_circuit(d, 2 * P))]:
            seed += 1
            name = f"d{d}_{cname}"
            index.append(write(circ, name, a.out, a.shots, seed, {"kind": cname}, lay))
        for preset, field, short in PRESETS:
            for strength in STRENGTHS:
                for pos, at in positions(d).items():
                    seed += 1
                    kw = {field: strength}
                    b = bw.preset_burst(base, preset, at=at, onset=ONSET, **kw)
                    circ = bw.add_bursts(base, burst=b)
                    name = f"d{d}_{short}_{field}{strength}_{pos}"
                    label = {"kind": "burst", "preset": preset, "position": pos,
                             "burst": {"x": b.x, "y": b.y, "onset_round": b.onset,
                                       "decay_length_coord_units": b.length,
                                       "decay_time_rounds": b.tau, "p_depol": b.p_depol,
                                       "p_phase": b.p_phase, "p_meas": b.p_meas},
                             "burst_obj": b}
                    index.append(write(circ, name, a.out, a.shots, seed, label, lay))
        print("done d =", d, flush=True)
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
