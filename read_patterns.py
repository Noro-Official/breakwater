"""Reads the burst set's detection events as one 4-bit pattern per data qubit per round.

    from read_patterns import load_patterns
    pat, mask, lay = load_patterns("events/d7_short_p_depol0.05_centre.dets.b8", "layout/d7.json")

pat[shot, round, data_qubit] has bit k set when neighbouring check k flipped in that round. The neighbours
are ordered (-1,-1), (+1,-1), (-1,+1), (+1,+1) in Stim's (x, y) coordinates. mask[data_qubit] has bit k set
when that neighbour exists (boundary qubits have fewer). X checks have no detector in round 0, so their bit
is always 0 there.

Running this file directly prints the sanity check from the README: how many qubits a simple
half-or-more rule would flag (roughly ERASER's rule, not GLADIATOR's).

    python read_patterns.py --root .
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import stim


def load_patterns(dets_path: str, layout_path: str):
    lay = json.load(open(layout_path))
    dets = stim.read_shot_data_file(path=dets_path, format="b8", num_detectors=lay["num_detectors"])
    shots, rounds, nd = dets.shape[0], lay["rounds"], len(lay["data_qubits"])
    pat = np.zeros((shots, rounds, nd), dtype=np.uint8)
    mask = np.zeros(nd, dtype=np.uint8)
    for j, dq in enumerate(lay["data_qubits"]):
        for k, nb in enumerate(dq["neighbours"]):
            if nb is None:
                continue
            mask[j] |= 1 << k
            for r, det in enumerate(nb["detector_per_round"]):
                if det is not None:
                    pat[:, r, j] |= dets[:, det].astype(np.uint8) << k
    return pat, mask, lay


POPCOUNT = np.array([bin(i).count("1") for i in range(16)], dtype=np.uint8)


def half_rule_flags(pat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Flags a data qubit in a round when at least half of its neighbouring checks flipped."""
    n_nbr = POPCOUNT[mask]                      # 2, 3 or 4
    need = np.ceil(n_nbr / 2).astype(np.uint8)  # 1, 2 or 2
    return POPCOUNT[pat] >= need[None, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    index = json.load(open(os.path.join(a.root, "index.json")))
    rows = []
    for e in index:
        d = int(e["name"].split("_")[0][1:])
        pat, mask, lay = load_patterns(os.path.join(a.root, "events", e["name"] + ".dets.b8"),
                                       os.path.join(a.root, "layout", f"d{d}.json"))
        fl = half_rule_flags(pat, mask)
        onset = lay["onset_round"]
        bulk = POPCOUNT[mask] == 4
        quiet = fl[:, 1:onset][:, :, bulk].sum(axis=2).mean()           # round 0 skipped, it has no X detectors
        early = fl[:, onset:onset + 10][:, :, bulk].sum(axis=2).mean()   # first 10 burst rounds
        late = fl[:, onset + 30:][:, :, bulk].sum(axis=2).mean()
        rows.append((e["name"], int(bulk.sum()), quiet, early, late))
    print("config | bulk data qubits | half-rule flags per round, rounds 1-19 | rounds 20-29 | rounds 50-59")
    for r in rows:
        print(f"{r[0]} | {r[1]} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f}")
    with open(os.path.join(a.root, "reference_half_rule.csv"), "w") as f:
        f.write("config,bulk_data_qubits,flags_per_round_quiet_r1_19,flags_per_round_r20_29,flags_per_round_r50_59\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f}\n")


if __name__ == "__main__":
    main()
