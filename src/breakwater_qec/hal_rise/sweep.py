"""Layout sweep: HAL hardware complexity against static burst exposure.

Reads a directory of PlacedCode files (from `research/experiments/hal_rise/export_layouts.py`), checks each code's
[[n, k]] against its label, and computes exposure profiles over a range of burst radii (in units of the
qubit pitch, since HAL-RISE has no calibrated footprint of its own; PACER's footprint is itself an axis).
Native rotated surface codes of matching distance are included as a local-layout reference.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .exposure import BurstModel, exposure_profile
from .layout import PlacedCode, surface_code

COST_TOLERANCES = (0.0, 0.02, 0.05, 0.10)
RADII_PITCHES = (1.0, 2.0, 3.0, 4.0)


def load_dir(path: Path) -> list[PlacedCode]:
    out = []
    for f in sorted(Path(path).glob("*.json")):
        if f.name == "export_log.json":
            continue
        pc = PlacedCode.from_json(f.read_text())
        m = re.match(r"\[\[(\d+), (\d+), (\d+)\]\]", str(pc.provenance.get("code", "")))
        if m:
            n, k = int(m.group(1)), int(m.group(2))
            if (pc.n, pc.k) != (n, k):
                raise ValueError(f"{f.name}: built [[{pc.n},{pc.k}]] but labelled {pc.provenance['code']}")
            pc.provenance["distance"] = int(m.group(3))
        out.append(pc)
    return out


def run(
    codes: list[PlacedCode],
    radii=RADII_PITCHES,
    pitch_mm: float = 1.15,
    *,
    common_grid: bool = False,
    grid_divisions: int = 4,
) -> list[dict]:
    """Score layouts on the historical per-layout grids or one impact grid per code and radius."""
    if grid_divisions <= 0:
        raise ValueError("grid divisions per pitch must be positive")
    rows = []
    dists = sorted({int(c.provenance["distance"]) for c in codes if c.provenance.get("distance")})
    refs = [surface_code(d) for d in dists if d and d >= 3]
    bounds_by_code = {}
    if common_grid:
        positions: dict[str, list] = {}
        for code in codes + refs:
            key = code.provenance.get("code", code.name)
            positions.setdefault(key, []).extend(code.positions_mm(pitch_mm))
        for key, parts in positions.items():
            xy = np.vstack(parts)
            bounds_by_code[key] = (xy.min(axis=0), xy.max(axis=0))
    for c in codes + refs:
        key = c.provenance.get("code", c.name)
        for r in radii:
            radius = r * pitch_mm
            bounds: tuple[float, float, float, float] | None = None
            if common_grid:
                lo, hi = bounds_by_code[key]
                x0, y0 = (float(v) for v in lo - radius)
                x1, y1 = (float(v) for v in hi + radius)
                bounds = (x0, y0, x1, y1)
            model = BurstModel(radius, pitch_mm, step_mm=pitch_mm / grid_divisions, bounds_mm=bounds)
            p = exposure_profile(c, model).as_dict()
            rows.append(
                {
                    **p,
                    "layout": c.name,
                    "code": c.provenance.get("code", c.name),
                    "producer": c.provenance.get("producer", c.provenance.get("builder")),
                    "hal_layout": c.provenance.get("hal_layout"),
                    "seed": c.provenance.get("seed"),
                    "n": c.n,
                    "k": c.k,
                    "distance": c.provenance.get("distance"),
                    "refined_from": c.provenance.get("refined_from"),
                    "hardware_complexity": c.hardware.get("hardware_complexity"),
                    "benchmark_error": c.hardware.get("benchmark_error"),
                    "num_tiers": c.hardware.get("num_tiers"),
                }
            )
    return rows


def report_markdown(rows: list[dict]) -> str:
    out = [
        "# HAL-RISE layout sweep",
        "",
        "Static burst exposure of EQuS HAL layouts (HAL-RISE, a Breakwater subproject). Burst model: every",
        "qubit within the radius is hit and hit data qubits are erased; positions scaled to PACER's 1.15 mm",
        "nearest-neighbour pitch. Uncorrectable area is the chip area where an impact erases the support of",
        "a logical operator, so that no decoder can recover even knowing the footprint. Estimated on a deterministic impact grid;",
        "not a logical error rate.",
        "",
        "| layout | code | HAL layout | hardware complexity | tiers | radius (pitches) | uncorrectable area (mm^2) | X / Z | hit area (mm^2) | mean data hit | max data hit | Tanner components |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in sorted(
        rows,
        key=lambda r: (
            r["n"],
            r["code"],
            str(r["hal_layout"]),
            str(r["seed"]),
            r["layout"],
            r["radius_in_pitches"],
        ),
    ):
        hc = r["hardware_complexity"]
        out.append(
            f"| {r['layout']} | {r['code']} | {r['hal_layout'] or 'native'} | "
            f"{'' if hc is None else f'{hc:.3f}'} | {'' if r['num_tiers'] is None else int(r['num_tiers'])} | "
            f"{r['radius_in_pitches']:g} | {r['uncorrectable_area_mm2']:.1f} | "
            f"{r['x_uncorrectable_area_mm2']:.1f} / {r['z_uncorrectable_area_mm2']:.1f} | "
            f"{r['hit_area_mm2']:.1f} | {r['mean_data_hit']:.2f} | {r['max_data_hit']} | "
            f"{r['mean_tanner_components']:.2f} |"
        )
    from .selection import markdown as selection_markdown

    originals = [row for row in rows if not row.get("refined_from")]
    return (
        "\n".join(out)
        + "\n\n"
        + selection_markdown(originals, 3.0)
        + "\n"
        + selection_markdown(originals, 4.0)
    )


def main(
    src: str, out: str, *, require_routed: bool = False, common_grid: bool = False, grid_divisions: int = 4
) -> None:
    from .selection import compare

    source = Path(src)
    layouts = load_dir(source)
    if not layouts:
        raise ValueError(f"no PlacedCode JSON files in {source}")
    rows = run(layouts, common_grid=common_grid, grid_divisions=grid_divisions)
    comparisons = [
        row
        for radius in RADII_PITCHES
        for tolerance in COST_TOLERANCES
        for row in compare(rows, radius, tolerance)
    ]
    if require_routed and not comparisons:
        raise ValueError(f"no original HAL layouts with valid routed complexity in {source}")
    export_log = source / "export_log.json"
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "hal_rise_sweep.json").write_text(json.dumps(rows, indent=1))
    (o / "hal_rise_sweep.md").write_text(report_markdown(rows))
    (o / "hal_rise_comparison.json").write_text(
        json.dumps(
            {
                "grid": {"common_per_code": common_grid, "divisions_per_pitch": grid_divisions},
                "comparisons": comparisons,
                "export_log": json.loads(export_log.read_text()) if export_log.exists() else None,
            },
            indent=1,
        )
    )
