"""Rebuild matched 2D qEC-embedding placements and evaluate static burst exposure.

This script deliberately labels the coordinates as pre-routing embeddings. HAL's
place-and-route stage can move qubits and change tier assignments; those need a
separate routed export before any circuit-level conclusion.

Usage:
  python rebuild_and_expose.py --repo PATH --hal PATH --breakwater-src PATH \
      --matched-csv PATH --out PATH [--keys rad3_3,gt2] [--radius-pitches 1,2,3,4]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

METHOD_TO_LAYOUT = {"b1_spectral": "spectral", "b1_mds": "mds", "b1_spring": "spring"}


def add_source_paths(repo: Path, hal: Path, breakwater_src: Path) -> None:
    os.environ["HAL_DIR"] = str(hal)
    for path in (repo, repo / "scripts" / "hal_comparison", hal, breakwater_src):
        value = str(path.resolve())
        if value not in sys.path:
            sys.path.insert(0, value)


def make_placed_code(code, graph, position_map, key: str, method: str, seed: int,
                     placed_code_type, hal_adapter) -> tuple[object, str]:
    hx, hz = hal_adapter.code_matrices(code)
    n = hx.shape[1]
    data_nodes = {int(v.index): v for v in graph.nodes if bool(v.is_data)}
    if sorted(data_nodes) != list(range(n)):
        raise ValueError(f"{key}: data-node indices are not 0..n-1")
    supports = {
        v: tuple(sorted(int(u.index) for u in graph.neighbors(v)
                        if bool(u.is_data) and int(graph.edges[v, u].get("val", 1)) != 0))
        for v in graph.nodes if not bool(v.is_data)
    }
    xsup = [tuple(np.flatnonzero(row)) for row in hx]
    zsup = [tuple(np.flatnonzero(row)) for row in hz]
    check_map = hal_adapter.generalized_toric_check_map(code) if key.startswith("gt") else None
    if check_map is not None:
        assignment = {v: check_map[int(v.index)] for v in supports}
        if not hal_adapter._verified(assignment, supports, xsup, zsup):
            raise ValueError(f"{key}: generalized-toric numbering failed support verification")
        rule = "generalized-toric numbering (verified)"
    else:
        assignment, rule = hal_adapter._assign_by_numbering(supports, xsup, zsup)
        if assignment is None:
            assignment = hal_adapter._assign_by_support(supports, xsup, zsup)
            rule = "unique support match (verified)"

    xxy = [None] * len(hx)
    zxy = [None] * len(hz)
    for node, (kind, row) in assignment.items():
        (xxy if kind == "x" else zxy)[row] = position_map[node]
    if any(p is None for p in xxy + zxy):
        raise ValueError(f"{key}: one or more check positions were not reconstructed")

    data_xy = np.array([position_map[data_nodes[i]] for i in range(n)], dtype=float)
    pc = placed_code_type(
        name=f"{key}_{method}_seed{seed}", hx=hx, hz=hz, data_xy=data_xy,
        xcheck_xy=np.asarray(xxy, dtype=float), zcheck_xy=np.asarray(zxy, dtype=float),
        hardware={}, provenance={
            "producer": "Yucheng-He/qec-embedding stage 1-2",
            "coordinate_stage": "continuous embedding + grid assignment; pre-HAL routing",
            "code_key": key, "method": method, "seed": seed,
            "seed_rule": "embedding seed = 42 + HAL run seed",
            "check_type_rule": rule,
        })
    return pc, rule


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True, help="qec-embedding checkout")
    ap.add_argument("--hal", type=Path, required=True, help="pinned HAL checkout")
    ap.add_argument("--breakwater-src", type=Path, required=True, help="Breakwater src directory")
    ap.add_argument("--matched-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keys", default="", help="optional comma-separated code keys")
    ap.add_argument("--groups", default="", help="optional comma-separated key:seed pairs")
    ap.add_argument("--radius-pitches", default="1,2,3,4")
    args = ap.parse_args()
    add_source_paths(args.repo, args.hal, args.breakwater_src)

    from hal_codes import generalized_toric, quantum_tanner, radial
    from harness import our_positions
    from breakwater_qec.hal_rise.exposure import BurstModel, exposure_profile
    from breakwater_qec.hal_rise.layout import PlacedCode
    from breakwater_qec.hal_rise import hal_adapter
    from types import SimpleNamespace

    args.out.mkdir(parents=True, exist_ok=True)
    wanted = {k.strip() for k in args.keys.split(",") if k.strip()}
    wanted_groups = set()
    for item in args.groups.split(","):
        if item.strip():
            key, seed = item.strip().rsplit(":", 1)
            wanted_groups.add((key, int(seed)))
    matched = list(csv.DictReader(args.matched_csv.open(newline="", encoding="utf-8-sig")))
    matched = [r for r in matched if (not wanted or r["key"] in wanted)
               and (not wanted_groups or (r["key"], int(r["seed"])) in wanted_groups)]
    radii = [float(x) for x in args.radius_pitches.split(",") if x.strip()]
    rows: list[dict] = []
    for group in matched:
        key, seed = group["key"], int(group["seed"])
        if key.startswith("gt"):
            code, graph, _ = generalized_toric(int(key[2:]))
        elif key.startswith("rad"):
            r, s = map(int, key[3:].split("_"))
            code, graph = radial(r, s)
        elif key.startswith("qt"):
            (hx, hz), graph = quantum_tanner(key[2:])
            code = SimpleNamespace(matrix_x=hx, matrix_z=hz)
        else:
            raise KeyError(f"unknown code key {key!r}")
        for method, layout in METHOD_TO_LAYOUT.items():
            positions = our_positions(graph, layout=layout, seed=42 + seed)
            pc, rule = make_placed_code(code, graph, positions, key, method, seed, PlacedCode, hal_adapter)
            layout_file = args.out / "layouts" / f"{pc.name}.json"
            layout_file.parent.mkdir(parents=True, exist_ok=True)
            layout_file.write_text(pc.to_json(), encoding="utf-8")
            for radius in radii:
                profile = exposure_profile(pc, BurstModel(radius * 1.15, pitch_mm=1.15))
                row = profile.as_dict()
                row.update({
                    "key": key, "method": method, "seed": seed,
                    "hardware_complexity": float(group[method]),
                    "layout_file": layout_file.name,
                    "check_type_rule": rule,
                    "coordinate_stage": "pre-HAL routing",
                })
                rows.append(row)
                print(json.dumps({"key": key, "method": method, "seed": seed,
                                  "radius_pitches": radius,
                                  "uncorrectable_area_mm2": row["uncorrectable_area_mm2"]}), flush=True)
    (args.out / "static_exposure.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out / "static_exposure.csv", index=False)
    (args.out / "run_manifest.json").write_text(json.dumps({
        "input_csv": str(args.matched_csv.resolve()),
        "qec_embedding_commit": "2a8a950",
        "hal_commit": "6fa604d0e2d526fd782f2eeb4c0f2de9cbc3088f",
        "breakwater_source": str(args.breakwater_src.resolve()),
        "radius_pitches": radii,
        "comparisons": len(matched),
        "selected_groups": [f"{r['key']}:{r['seed']}" for r in matched],
        "layout_records": len(matched) * len(METHOD_TO_LAYOUT),
        "profiles": len(rows),
        "interpretation": "static geometric erasure screen only; not a circuit-level logical-failure result",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
