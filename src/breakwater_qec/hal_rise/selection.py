"""Exposure-aware choice among hardware-equivalent layouts.

HAL produces many layouts of one code (layout algorithms, random seeds) whose hardware complexity is close.
`select` keeps, per code, the layouts within a relative tolerance of the cheapest one, picks the one with
the least uncorrectable area at a stated burst radius, and reports what that choice saves against the
cheapest layout and against the median eligible layout. `pareto` lists the layouts no other layout beats
on both hardware complexity and uncorrectable area.
"""

from __future__ import annotations

import math
import statistics


def _rows(rows: list[dict], radius_pitches: float) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        cost = r.get("hardware_complexity")
        if (
            r.get("producer") == "EQuS HAL"
            and cost is not None
            and math.isfinite(cost)
            and cost >= 0
            and abs(r["radius_in_pitches"] - radius_pitches) < 1e-9
        ):
            by.setdefault(r["code"], []).append(r)
    return by


def select(rows: list[dict], radius_pitches: float, tolerance: float = 0.02) -> list[dict]:
    out = []
    for code, rs in sorted(_rows(rows, radius_pitches).items()):
        c0 = min(r["hardware_complexity"] for r in rs)
        cheapest = min(rs, key=lambda r: (r["hardware_complexity"], r["uncorrectable_area_mm2"], r["layout"]))
        eligible = [r for r in rs if r["hardware_complexity"] <= c0 * (1 + tolerance)]
        best = min(
            eligible, key=lambda r: (r["uncorrectable_area_mm2"], r["hardware_complexity"], r["layout"])
        )
        med = statistics.median(r["uncorrectable_area_mm2"] for r in eligible)
        out.append(
            {
                "code": code,
                "radius_pitches": radius_pitches,
                "tolerance": tolerance,
                "layouts": len(rs),
                "eligible": len(eligible),
                "chosen": best["layout"],
                "chosen_complexity": best["hardware_complexity"],
                "chosen_uncorrectable_mm2": best["uncorrectable_area_mm2"],
                "cheapest": cheapest["layout"],
                "cheapest_uncorrectable_mm2": cheapest["uncorrectable_area_mm2"],
                "median_eligible_uncorrectable_mm2": med,
            }
        )
    return out


def compare(rows: list[dict], radius_pitches: float, tolerance: float = 0.02) -> list[dict]:
    """Compare original selection and rerouted refinement under the same original HAL cost cap."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("hardware cost tolerance must be finite and nonnegative")

    def choice(row):
        return {
            key: row.get(key)
            for key in ("layout", "refined_from", "hardware_complexity", "uncorrectable_area_mm2")
        }

    def exposure_order(row):
        return row["uncorrectable_area_mm2"], row["hardware_complexity"], row["layout"]

    comparisons = []
    for code, candidates in sorted(_rows(rows, radius_pitches).items()):
        originals = [row for row in candidates if not row.get("refined_from")]
        refined = [row for row in candidates if row.get("refined_from")]
        if not originals:
            continue
        baseline = min(
            originals,
            key=lambda row: (row["hardware_complexity"], row["uncorrectable_area_mm2"], row["layout"]),
        )
        cap = baseline["hardware_complexity"] * (1 + tolerance)
        eligible_originals = [row for row in originals if row["hardware_complexity"] <= cap]
        eligible_refined = [row for row in refined if row["hardware_complexity"] <= cap]
        selected = min(eligible_originals, key=exposure_order)
        best_refined = min(eligible_refined, key=exposure_order, default=None)
        comparisons.append(
            {
                "code": code,
                "radius_pitches": radius_pitches,
                "tolerance": tolerance,
                "cost_cap": cap,
                "baseline": choice(baseline),
                "selected": choice(selected),
                "refined": choice(best_refined) if best_refined is not None else None,
                "original_count": len(originals),
                "refined_count": len(refined),
                "eligible_original_count": len(eligible_originals),
                "eligible_refined_count": len(eligible_refined),
            }
        )
    return comparisons


def pareto(rows: list[dict], radius_pitches: float) -> dict[str, list[dict]]:
    out = {}
    for code, rs in _rows(rows, radius_pitches).items():
        front = [
            r
            for r in rs
            if not any(
                (
                    o["hardware_complexity"] <= r["hardware_complexity"]
                    and o["uncorrectable_area_mm2"] <= r["uncorrectable_area_mm2"]
                    and (
                        o["hardware_complexity"] < r["hardware_complexity"]
                        or o["uncorrectable_area_mm2"] < r["uncorrectable_area_mm2"]
                    )
                )
                for o in rs
            )
        ]
        out[code] = sorted(
            (
                {
                    "layout": r["layout"],
                    "hardware_complexity": r["hardware_complexity"],
                    "uncorrectable_area_mm2": r["uncorrectable_area_mm2"],
                }
                for r in front
            ),
            key=lambda x: x["hardware_complexity"],
        )
    return out


def markdown(rows: list[dict], radius_pitches: float = 4.0, tolerance: float = 0.02) -> str:
    sel = select(rows, radius_pitches, tolerance)
    lines = [
        f"## Exposure-aware selection (radius {radius_pitches:g} pitches, complexity within {tolerance:.0%} of the cheapest)",
        "",
        "| code | layouts | eligible | chosen | its area (mm^2) | cheapest layout's area | median eligible area |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for s in sel:
        lines.append(
            f"| {s['code']} | {s['layouts']} | {s['eligible']} | {s['chosen']} | {s['chosen_uncorrectable_mm2']:.1f} | "
            f"{s['cheapest_uncorrectable_mm2']:.1f} | {s['median_eligible_uncorrectable_mm2']:.1f} |"
        )
    return "\n".join(lines) + "\n"
