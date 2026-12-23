"""Ingest a results tree: check its certificates, then regenerate every result page from the data.

    breakwater ingest RESULTS [--recompute] [--out docs/results]

RESULTS is a checkout of the `results` branch (or any folder with the same layout):

    campaigns/state/                 M3 and M4 campaign state (events, quiet baselines, blocks, results)
    open_model/run_*/                open-model study runs (one sub-folder per configuration, summary.json)
    bench/*/bench.json               benchmark runs
    hal_rise/run_*/<code tag>/       HAL-RISE sweeps; export_log.json holds refinement records
    local_runs/<date>/DONE.md        notes from a run outside CI (copied into the manifest)

For each part present, ingest verifies the evidence certificate if there is one (refusing to publish a part
whose certificate fails), writes the derived pages and copies the result JSON into OUT, then writes
OUT/ingest_manifest.json naming every source, its certificate chain root and the verdict of each check.
Parts that are absent are reported as absent, never filled in. The newest run of each kind is used unless
a path is given.
"""

from __future__ import annotations

import json
import shutil
import statistics
import time
from pathlib import Path

from breakwater_qec import certify


def _newest(root: Path, pattern: str, must: str) -> Path | None:
    c = [p for p in root.glob(pattern) if (p / must).exists()]
    return max(c, key=lambda p: (p.stat().st_mtime, p.name)) if c else None


def _check(folder: Path, recompute: bool) -> dict:
    if not (folder / certify.CERT_NAME).exists():
        return {"certificate": "absent"}
    r = certify.verify(folder, recompute=recompute)
    return {
        "certificate": "valid" if r["valid"] else "INVALID",
        "chain_root": r["chain_root"],
        "checks": r["checks"],
        "problems": r["problems"],
        "recomputed": recompute,
        "reproduction": r.get("reproduction"),
    }


def _campaigns(state: Path, out: Path, recompute: bool) -> dict:
    from . import campaigns, report

    m3 = state / "m3" / "m3" / "result.json"
    if not m3.exists():
        return {"status": "absent"}
    chk = _check(state, recompute)
    if chk["certificate"] == "INVALID":
        return {"status": "refused", **chk}
    shutil.copyfile(m3, out / "m3_result.json")
    for src, dst in (
        (state / "fabricate" / "result.json", "m4_fabricate_result.json"),
        (state / "sensing" / "m3" / "result.json", "m4_sensing_result.json"),
    ):
        if src.exists():
            shutil.copyfile(src, out / dst)
    st = campaigns.status(state)
    (out / "campaign_status.md").write_text(
        "# Campaign status\n\n```\n" + campaigns.status_text(st) + "\n```\n"
    )
    rep = report.build(results=out, runs=state)
    (out / "decision_report.md").write_text(rep.to_markdown())
    return {
        "status": "ingested",
        "source": str(state),
        **chk,
        "m4_form": st.get("m4_form_unlocked"),
        "decision": json.loads(m3.read_text()).get("decision"),
    }


def _open_model(run: Path | None, out: Path, recompute: bool, m3_result: Path) -> dict:
    from . import model_comparison

    if run is None:
        return {"status": "absent"}
    chk = _check(run, recompute)
    if chk["certificate"] == "INVALID":
        return {"status": "refused", **chk}
    shutil.copyfile(run / "summary.json", out / "open_model_summary.json")
    summary = json.loads((run / "summary.json").read_text())
    rows = model_comparison.from_files(run / "summary.json", out / "robustness_map.json", m3_result)
    (out / "open_model_vs_pacer.md").write_text(model_comparison.markdown(rows))
    (out / "open_model_vs_pacer.json").write_text(json.dumps(rows, indent=1))
    incomplete = sorted(k for k, v in summary.items() if v.get("note") == "incomplete")
    verdicts: dict[str, int] = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    return {
        "status": "ingested",
        "source": str(run),
        **chk,
        "incomplete_configs": incomplete,
        "verdicts": verdicts,
    }


def _bench(runs: list[Path], out: Path) -> dict:
    from breakwater_qec.open_model import benchmark

    runs = [r for r in runs if (r / "bench.json").exists()]
    if not runs:
        return {"status": "absent"}
    (out / "benchmark_results.md").write_text("# Benchmark results\n\n" + benchmark.table(runs) + "\n")
    heads = {}
    for r in runs:
        b = json.loads((r / "bench.json").read_text())
        heads[r.name] = {
            "tier": b["tier"],
            "split": b["split"],
            "policy": b["policy"],
            "headline": b.get("headline", benchmark.headline(b)),
        }
    return {"status": "ingested", "sources": [str(r) for r in runs], "runs": heads}


def hal_refine_summary(tag_dirs: list[Path]) -> tuple[str, dict]:
    """Refinement after HAL re-routing: area and HAL's hardware cost before and after, and selection with and
    without refined layouts in the pool."""
    from breakwater_qec.hal_rise import selection

    lines = [
        "# HAL-RISE refinement after re-routing in HAL",
        "",
        "Each refined placement was written back into HAL, routed by HAL and kept only if HAL left the",
        "positions unchanged. Hardware complexity is HAL's own figure for the routed layout.",
        "",
        "| code | refined | positions kept | mean area before → after (mm², 4 pitches) | "
        "median complexity change | worse complexity |",
        "|---|---|---|---|---|---|",
    ]
    info: dict = {}
    sel_lines = [
        "",
        "## Selection with refined layouts in the pool (4 pitches, within 2% of the cheapest)",
        "",
        "| code | pool | chosen | complexity | uncorrectable (mm²) |",
        "|---|---|---|---|---|",
    ]
    for d in tag_dirs:
        log = json.loads((d / "export_log.json").read_text()) if (d / "export_log.json").exists() else []
        recs = [r for r in log if "refined_from" in r]
        kept = [r for r in recs if r.get("ok") and r.get("positions_kept")]
        if recs:
            ab = statistics.mean(r["area_before"] for r in recs)
            aa = statistics.mean(r["area_after"] for r in recs)
            dcx = [
                r["hardware_complexity"] - r["hardware_complexity_before"]
                for r in kept
                if r.get("hardware_complexity") is not None
                and r.get("hardware_complexity_before") is not None
            ]
            med = f"{statistics.median(dcx):+.3f}" if dcx else "–"
            worse = sum(1 for x in dcx if x > 1e-9)
            lines.append(
                f"| {d.name} | {len(recs)} | {len(kept)} | {ab:.1f} → {aa:.1f} | {med} | {worse} of {len(dcx)} |"
            )
            info[d.name] = {
                "refined": len(recs),
                "positions_kept": len(kept),
                "area_before": ab,
                "area_after": aa,
                "complexity_change_median": statistics.median(dcx) if dcx else None,
                "complexity_worse": worse,
                "errors": [r.get("error") for r in recs if not r.get("ok")][:5],
            }
        sweep = d / "analysis" / "hal_rise_sweep.json"
        if sweep.exists():
            rows = [r for r in json.loads(sweep.read_text()) if r.get("hardware_complexity") is not None]
            for label, pool in (
                ("HAL only", [r for r in rows if not r["layout"].endswith("_refined")]),
                ("HAL + refined", rows),
            ):
                for s in selection.select(pool, 4.0):
                    sel_lines.append(
                        f"| {s['code']} | {label} | {s['chosen']} | {s['chosen_complexity']:.3f} | "
                        f"{s['chosen_uncorrectable_mm2']:.1f} |"
                    )
                    info.setdefault(d.name, {}).setdefault("selection", {})[label] = s
    return "\n".join(lines + sel_lines) + "\n", info


def _hal(run: Path | None, out: Path) -> dict:
    if run is None:
        return {"status": "absent"}
    tags = sorted(
        p
        for p in run.iterdir()
        if p.is_dir() and ((p / "export_log.json").exists() or (p / "analysis").exists())
    )
    if not tags:
        return {"status": "absent"}
    text, info = hal_refine_summary(tags)
    (out / "hal_rise_refine.md").write_text(text)
    return {"status": "ingested", "source": str(run), "codes": info}


def ingest(
    results: str | Path,
    out: str | Path | None = None,
    recompute: bool = False,
    open_run: str | Path | None = None,
    hal_run: str | Path | None = None,
) -> dict:
    from .report import _repo_path

    R = Path(results)
    O = Path(out) if out else _repo_path("docs/results")
    O.mkdir(parents=True, exist_ok=True)
    if not (O / "robustness_map.json").exists():
        shutil.copyfile(_repo_path("docs/results") / "robustness_map.json", O / "robustness_map.json")
    state = R / "campaigns" / "state"
    man: dict = {"ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "results_root": str(R)}
    man["campaigns"] = _campaigns(state, O, recompute)
    om = Path(open_run) if open_run else _newest(R / "open_model", "run_*", "summary.json")
    man["open_model"] = _open_model(om, O, recompute, state / "m3" / "m3" / "result.json")
    man["benchmark"] = _bench(sorted((R / "bench").glob("*")) if (R / "bench").exists() else [], O)
    hr = (
        Path(hal_run)
        if hal_run
        else (
            max((R / "hal_rise").glob("run_*"), key=lambda p: p.stat().st_mtime)
            if (R / "hal_rise").exists() and any((R / "hal_rise").glob("run_*"))
            else None
        )
    )
    man["hal_rise"] = _hal(hr, O)
    notes = sorted((R / "local_runs").glob("*/DONE.md")) if (R / "local_runs").exists() else []
    man["local_run_notes"] = [str(p) for p in notes]
    man["refused"] = [k for k, v in man.items() if isinstance(v, dict) and v.get("status") == "refused"]
    (O / "ingest_manifest.json").write_text(json.dumps(man, indent=1, default=str))
    return man
