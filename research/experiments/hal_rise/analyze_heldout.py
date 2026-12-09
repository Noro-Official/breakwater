"""Analyze a completed HAL-RISE held-out run against its frozen protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

from breakwater_qec.hal_rise import selection, sweep


def load_cohort(root: Path, protocol: dict) -> tuple[list, list[dict]]:
    """Read all attempts, with one explicit status per requested original and refinement."""
    layouts = []
    audit = []
    for seed in range(protocol["seed_start"], protocol["seed_stop_inclusive"] + 1):
        directory = root / f"seed-{seed}"
        records = json.loads((directory / "export_log.json").read_text())
        by_tag = {}
        for record in records:
            by_tag.setdefault(record["tag"], []).append(record)
        exports = {code.name: code for code in sweep.load_dir(directory)}
        covered_exports = set()
        for algorithm in protocol["algorithms"]:
            name = f'{protocol["code"]}_{algorithm}_s{seed}'
            tag = "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
            original_attempts = by_tag.get(tag, [])
            if not original_attempts:
                raise ValueError(f"seed {seed}: missing original attempt for {tag}")
            for kind, key in (("original", tag), ("refined", f"{tag}_refined")):
                attempts = by_tag.get(key, [])
                export = exports.get(key)
                if export:
                    covered_exports.add(key)
                cost = export.hardware.get("hardware_complexity") if export else None
                routed = (export is not None and cost is not None and math.isfinite(cost) and cost >= 0
                          and any(record["ok"] and (kind == "original" or record.get("positions_kept"))
                                  for record in attempts))
                if export and (export.provenance.get("code") != protocol["code"]
                               or export.provenance.get("seed") != seed
                               or export.provenance.get("hal_layout") != algorithm
                               or export.provenance.get("refined_from") != (tag if kind == "refined" else None)):
                    raise ValueError(f"export provenance does not match requested candidate: {key}")
                if routed:
                    layouts.append(export)
                audit.append({"tag": key, "seed": seed, "algorithm": algorithm, "kind": kind,
                              "admitted": routed, "attempts": attempts})
        if exports.keys() - covered_exports:
            raise ValueError(f"seed {seed}: unexpected exports {sorted(exports.keys() - covered_exports)}")
    return layouts, audit


def geometry_key(layout) -> str:
    """Fingerprint labelled data and check coordinates and CSS matrices."""
    digest = hashlib.sha256()
    for field in ("hx", "hz", "data_xy", "xcheck_xy", "zcheck_xy"):
        array = getattr(layout, field)
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def summarize(rows: list[dict], radius: float, tolerance: float) -> dict:
    """Report pooled decisions and a separate paired comparison within each seed."""
    pooled, = selection.compare(rows, radius, tolerance)
    block_rows = sorted((row for row in rows if row["producer"] == "EQuS HAL"), key=lambda row: row["seed"])
    blocks = []
    for seed, cohort in itertools.groupby(block_rows, key=lambda row: row["seed"]):
        choice = selection.compare(list(cohort), radius, tolerance)
        if not choice:
            continue
        block, = choice
        original = block["selected"]["uncorrectable_area_mm2"]
        refined = block["refined"]
        best = min(original, refined["uncorrectable_area_mm2"]) if refined else original
        block["refinement_gain_mm2"] = original - best
        block["seed"] = seed
        blocks.append(block)

    gains = [block["refinement_gain_mm2"] for block in blocks]
    return {"pooled": pooled, "per_seed": blocks,
            "seed_summary": {"scored": len(blocks),
                             "with_eligible_refinement": sum(block["refined"] is not None for block in blocks),
                             "strictly_better_after_adding_refinements": sum(gain > 1e-9 for gain in gains),
                             "median_refinement_gain_mm2": statistics.median(gains)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.root / "protocol.json").read_text())
    layouts, audit = load_cohort(args.root, protocol)
    radius = protocol["primary"]["radius_pitches"]
    tolerance = protocol["primary"]["cost_tolerance"]
    rows = sweep.run(layouts, radii=protocol["radius_pitches"], common_grid=True)
    fine_rows = sweep.run(layouts, radii=(radius,), common_grid=True, grid_divisions=8)
    report = {
        "protocol": protocol,
        "audit": audit,
        "geometry_counts": {
            kind: len({geometry_key(layout) for layout in layouts
                       if bool(layout.provenance.get("refined_from")) == (kind == "refined")})
            for kind in ("original", "refined")
        },
        "grid_four": summarize(rows, radius, tolerance),
        "grid_eight": summarize(fine_rows, radius, tolerance),
        "decision_grid_four": [
            choice for r in protocol["radius_pitches"] for t in protocol["cost_tolerances"]
            for choice in selection.compare(rows, r, t)
        ],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "heldout_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    table = [{**row, "grid_divisions": divisions} for divisions, cohort in ((4, rows), (8, fine_rows))
             for row in cohort if row["producer"] == "EQuS HAL"]
    with (args.out / "heldout_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
