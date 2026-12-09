"""Place and route codes with EQuS HAL and export every layout as a PlacedCode JSON file.

Run where HAL is installed (see .github/workflows/hal-rise.yml):
    python experiments/hal_rise/export_layouts.py OUT_DIR [--quick]

Codes: generalized toric codes from HAL's own parameter table (hal/codes/gt_params.csv) and HAL's
[[16,2,4]] radial code, under each HAL layout option, plus spring with three seeds. HAL takes no seed
argument and draws from numpy's and Python's global RNGs, so both are seeded before every run (seed 0
unless stated). Run 45184044366 predates this and seeded only the spring runs; its community layout of
[[24,4,4]] differs from an earlier run's (hardware complexity 1.847 against 1.980).
"""

import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from breakwater_qec.hal_rise import hal_adapter

CODES_FULL = ["[[24, 4, 4]]", "[[42, 6, 6]]", "[[72, 8, 8]]", "[[144, 12, 12]]"]
CODES_QUICK = ["[[24, 4, 4]]"]
LAYOUTS_FULL = ["community", "spectral", "circular", "grid", ("spring", 0), ("spring", 1), ("spring", 2)]
LAYOUTS_QUICK = ["community", ("spring", 0)]
ALGORITHMS = ["community", "spectral", "circular", "grid", "spring"]


def gt_code(label: str):
    import csv
    import os
    import hal.codes as hc
    from hal.codes.generalized_toric_codes import GeneralizedToricCode
    # gt_params.csv is not installed with the package; read it from a checkout of the same commit
    src = os.environ.get("HAL_SRC")
    path = (Path(src) / "hal/codes" if src else Path(hc.__file__).parent) / "gt_params.csv"
    for row in csv.DictReader(open(path)):
        if row["[[n, k, d]]"] == label:
            a1 = tuple(int(v) for v in row["a1"].strip("()").split(","))
            a2 = tuple(int(v) for v in row["a2"].strip("()").split(","))
            code = GeneralizedToricCode.from_paper_parameters(
                a=int(row["f_x_exp"]), b=int(row["f_y_exp"]), c=int(row["g_x_exp"]), d=int(row["g_y_exp"]),
                lattice_vectors=(a1, a2))
            return code, {"family": "generalized toric", "params": row}
    raise KeyError(label)


def _layout_class(skip_artifacts: bool):
    from hal.hal import HardwareAwareLayout

    if not skip_artifacts:
        return HardwareAwareLayout

    class ExportOnlyLayout(HardwareAwareLayout):
        def save(self, path=None) -> None:
            """Omit HAL's intermediate disk artifacts and figures."""

    return ExportOnlyLayout


def reroute_refined(pc, code, layout, seed, grid, hx, hz, cmap, out, radius_pitches, meta, layout_class) -> dict:
    """Refine `pc` for exposure, write the permuted positions into a fresh HAL placement, route and export it.

    The fresh placement repeats the original one (same algorithm, same seeds), then every Tanner node is moved
    to its refined position before routing. The exported layout must carry exactly the refined positions;
    otherwise HAL moved them during routing and the result is recorded as not comparable.
    """
    from breakwater_qec.hal_rise.exposure import BurstModel
    from breakwater_qec.hal_rise.refine import refine
    t0 = time.time()
    ref, rlog = refine(pc, BurstModel(radius_pitches * 1.15, 1.15), iters=1000, seed=0, max_seconds=150)
    old = np.vstack([pc.data_xy, pc.xcheck_xy, pc.zcheck_xy])
    new = np.vstack([ref.data_xy, ref.xcheck_xy, ref.zcheck_xy])
    move = {tuple(map(float, o)): tuple(map(float, n)) for o, n in zip(old, new)}
    rec = {"tag": ref.name, "refined_from": pc.name, **rlog}
    try:
        np.random.seed(0 if seed is None else seed)
        random.seed(0 if seed is None else seed)
        h = layout_class(name=ref.name, directory_path=str(out / "hal_runs"), tanner_graph=code.graph)
        h.place(layout=layout, grid_size=grid)
        g = h.tiers[0].G
        for v in list(g.nodes):
            p = g.nodes[v].get("pos")
            if p is None:
                continue
            key = tuple(map(float, p))
            if key not in move:
                raise ValueError("the repeated placement differs from the original one")
            q = move[key]
            g.nodes[v]["pos"] = type(p)(int(round(c)) if isinstance(p[0], (int, np.integer)) else c for c in q)
        h.route()
        pc2 = hal_adapter.export(h, hx, hz, ref.name, check_map=cmap, provenance={
            **ref.provenance, "hal_layout": layout, "seed": seed, "grid_size": grid})
        same = (np.allclose(pc2.data_xy, ref.data_xy) and np.allclose(pc2.xcheck_xy, ref.xcheck_xy)
                and np.allclose(pc2.zcheck_xy, ref.zcheck_xy))
        rec.update(ok=True, positions_kept=bool(same), hardware_complexity=pc2.hardware.get("hardware_complexity"),
                   hardware_complexity_before=pc.hardware.get("hardware_complexity"), hardware=pc2.hardware)
        if same:
            (out / f"{ref.name}.json").write_text(pc2.to_json())
    except Exception as exc:
        rec.update(ok=False, error=repr(exc), trace=traceback.format_exc()[-2000:])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--grid-size", type=int, default=0, help="HAL grid size (default: 4 * ceil(sqrt(nodes)))")
    ap.add_argument("--seeds", type=int, default=0, help="run every layout algorithm with seeds 0..N-1 instead of the default set")
    ap.add_argument("--seed-start", type=int, default=0,
                    help="first seed of the --seeds range (use a disjoint range for held-out evaluation)")
    ap.add_argument("--refine", type=float, default=0.0,
                    help="also refine each layout for exposure at this burst radius (pitches) and re-route it in HAL")
    ap.add_argument("--skip-hal-artifacts", action="store_true",
                    help="write Breakwater JSON and logs without HAL intermediate grids and plots")
    ap.add_argument("--codes", default="", help="comma-separated code labels to run, e.g. '[[24, 4, 4]]' (default: all)")
    a = ap.parse_args()
    if a.seeds < 0 or a.seed_start < 0 or (a.seed_start and not a.seeds):
        ap.error("use a positive --seeds count with a nonnegative --seed-start")
    layout_class = _layout_class(a.skip_hal_artifacts)
    from hal.codes.radial_codes import RadialCode
    import hal
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = [c.strip() + "]]" if not c.strip().endswith("]]") else c.strip() for c in a.codes.split("]],") if c.strip()]
    labels = wanted or (CODES_QUICK if a.quick else CODES_FULL)
    codes = [(lbl, *gt_code(lbl)) for lbl in labels if lbl.startswith("[[")]
    if not a.quick and (not wanted or "radial_r2_s2" in a.codes):
        rc = RadialCode(s=2, r=2)
        codes.append(("radial_r2_s2", rc, {"family": "radial", "params": {"r": 2, "s": 2}}))
    log = []
    for label, code, meta in codes:
        hx, hz = hal_adapter.code_matrices(code)
        layouts = ([(alg, s) for alg in ALGORITHMS for s in range(a.seed_start, a.seed_start + a.seeds)] if a.seeds
                   else (LAYOUTS_QUICK if a.quick else LAYOUTS_FULL))
        for lay in layouts:
            layout, seed = (lay if isinstance(lay, tuple) else (lay, None))
            tag = f"{label}_{layout}" + (f"_s{seed}" if seed is not None else "")
            safe = "".join(ch if ch.isalnum() else "_" for ch in tag).strip("_")
            nodes = code.graph.number_of_nodes()
            grid = a.grid_size or 4 * int(np.ceil(np.sqrt(nodes)))
            t0 = time.time()
            try:
                # HAL draws from numpy's and Python's global RNGs (spring layout, community detection, routing
                # order); seed both for every run so each exported layout can be regenerated
                np.random.seed(0 if seed is None else seed)
                random.seed(0 if seed is None else seed)
                h = layout_class(name=safe, directory_path=str(out / "hal_runs"), tanner_graph=code.graph)
                h.place(layout=layout, grid_size=grid)
                h.route()
                cmap = (hal_adapter.generalized_toric_check_map(code)
                        if meta["family"] == "generalized toric" else None)
                pc = hal_adapter.export(h, hx, hz, safe, check_map=cmap, provenance={
                    "code": label, **meta, "hal_layout": layout, "seed": seed, "grid_size": grid,
                    "hal_version": getattr(hal, "__version__", "0.1.0")})
                (out / f"{safe}.json").write_text(pc.to_json())
                log.append({"tag": safe, "ok": True, "seconds": round(time.time() - t0, 1),
                            "hardware_complexity": pc.hardware.get("hardware_complexity")})
                if a.refine:
                    log.append(reroute_refined(pc, code, layout, seed, grid, hx, hz, cmap, out,
                                               a.refine, meta, layout_class))
            except Exception as exc:
                log.append({"tag": safe, "ok": False, "seconds": round(time.time() - t0, 1), "error": repr(exc),
                            "trace": traceback.format_exc()[-2000:]})
            print(json.dumps(log[-1])[:300], flush=True)
    (out / "export_log.json").write_text(json.dumps(log, indent=1))
    return 0 if any(r["ok"] for r in log) else 1


if __name__ == "__main__":
    sys.exit(main())
