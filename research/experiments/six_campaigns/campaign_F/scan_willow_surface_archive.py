"""Scan Willow 105Q detector-event shots over HTTP byte ranges.

The program reads the public ZIP's detector stream, metadata and ideal Stim
circuit member-by-member. It never saves raw measurements or the full archive.
It reports count-based temporal candidates, not independently classified
radiation impacts. Acquisition order for these shots is not guaranteed by the
archive README and is treated as an assumption checked by a shuffle control.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import stim

from remote_range_zip import RemoteRangeFile


WINDOW = 100
THRESHOLD_Z = 5.0
MERGE_SHOTS = 2000
POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little").sum(axis=1)


def summarize_counts(counts: np.ndarray) -> tuple[list[dict], float, float]:
    if len(counts) <= WINDOW:
        return [], math.nan, math.nan
    csum = np.concatenate(([0.0], np.cumsum(counts, dtype=np.float64)))
    smooth = (csum[WINDOW:] - csum[:-WINDOW]) / WINDOW
    median = float(np.median(smooth))
    mad = float(np.median(np.abs(smooth - median)))
    scale = 1.4826 * mad
    if scale <= 0:
        z = np.zeros_like(smooth)
    else:
        z = (smooth - median) / scale
    candidates = np.flatnonzero(z > THRESHOLD_Z)
    groups = []
    if len(candidates):
        cuts = np.flatnonzero(np.diff(candidates) > MERGE_SHOTS) + 1
        for group in np.split(candidates, cuts):
            peak = int(group[np.argmax(z[group])])
            groups.append({
                "shot_start": int(group[0]),
                "shot_end_exclusive": int(group[-1] + WINDOW),
                "peak_z": float(z[peak]),
                "peak_shot": int(peak + WINDOW // 2),
                "above_threshold_windows": int(len(group)),
            })
    if len(counts) > 2 and np.std(counts[:-1]) and np.std(counts[1:]):
        corr = float(np.corrcoef(counts[:-1], counts[1:])[0, 1])
        corr_z = float(np.arctanh(np.clip(corr, -0.999999, 0.999999)) * math.sqrt(len(counts) - 3))
    else:
        corr, corr_z = math.nan, math.nan
    return groups, corr, corr_z


def read_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo) -> bytes:
    with archive.open(member) as f:
        return f.read()


def run_scan(archive: zipfile.ZipFile, run_id: str, members: dict[str, zipfile.ZipInfo],
             rng: np.random.Generator) -> dict:
    metadata = json.loads(read_member(archive, members["metadata.json"]).decode("utf-8"))
    circuit = stim.Circuit(read_member(archive, members["circuit_ideal.stim"]).decode("utf-8"))
    raw = read_member(archive, members["detection_events.b8"])
    detectors = circuit.num_detectors
    bytes_per_shot = (detectors + 7) // 8
    if len(raw) % bytes_per_shot:
        raise ValueError(f"{run_id}: detection file is not whole b8 records")
    records = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bytes_per_shot)
    if records.shape[0] != int(metadata["shots"]):
        raise ValueError(f"{run_id}: metadata/data shot count mismatch")
    counts = POPCOUNT[records].sum(axis=1, dtype=np.uint32)
    if detectors % 8:
        valid_mask = (1 << (detectors % 8)) - 1
        last = records[:, -1]
        counts -= POPCOUNT[last]
        counts += POPCOUNT[last & valid_mask]

    events, corr, corr_z = summarize_counts(counts)
    shuffled_events, _, _ = summarize_counts(rng.permutation(counts))
    rounds = int(metadata["rounds"])
    distance = int(metadata["distance"])
    path_parts = PurePosixPath(run_id).parts
    patch = path_parts[-3]
    basis = path_parts[-2]
    return {
        "run_id": run_id,
        "patch": patch,
        "distance": distance,
        "basis": basis,
        "rounds": rounds,
        "shots": int(records.shape[0]),
        "detectors_per_shot": detectors,
        "exposure_cycles": int(records.shape[0] * rounds),
        "lag1_correlation": corr,
        "lag1_fisher_z": corr_z,
        "candidate_count": len(events),
        "strong_candidate_count_z_gt_8": sum(e["peak_z"] > 8 for e in events),
        "shuffled_candidate_count": len(shuffled_events),
        "events": events,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True)
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="", help="optional archive path prefix for a small subset")
    ap.add_argument("--limit", type=int, default=0, help="maximum runs, zero means all")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    started = time.perf_counter()
    with zipfile.ZipFile(RemoteRangeFile(args.url, args.size, block_size=32 * 1024 * 1024,
                                        cache_blocks=8)) as archive:
        by_run: dict[str, dict[str, zipfile.ZipInfo]] = {}
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if path.name not in {"metadata.json", "circuit_ideal.stim", "detection_events.b8"}:
                continue
            if not re.match(r"d[357]_at_", path.parts[1] if len(path.parts) > 1 else ""):
                continue
            if args.prefix and args.prefix not in info.filename:
                continue
            by_run.setdefault(str(path.parent), {})[path.name] = info
        ready = [(name, files) for name, files in by_run.items()
                 if all(k in files for k in ("metadata.json", "circuit_ideal.stim", "detection_events.b8"))]
        ready.sort(key=lambda row: row[1]["detection_events.b8"].header_offset)
        if args.limit:
            ready = ready[:args.limit]
        rng = np.random.default_rng(args.seed)
        results = [run_scan(archive, run_id, files, rng) for run_id, files in ready]

    all_events = [event | {"run_id": run["run_id"], "distance": run["distance"],
                           "basis": run["basis"], "rounds": run["rounds"]}
                  for run in results for event in run["events"]]
    events_n = sum(r["candidate_count"] for r in results)
    shuffled_n = sum(r["shuffled_candidate_count"] for r in results)
    lagz = np.array([r["lag1_fisher_z"] for r in results], dtype=float)
    cycles = sum(r["exposure_cycles"] for r in results)
    summary = {
        "experiment": "independent count-based candidate scan of public Willow 105Q surface-code detector streams",
        "source": {"dataset": "Google 105-qubit surface-code d3/d5/d7 release",
                   "record_uri": "https://zenodo.org/records/13273331",
                   "dataset_member": "google_105Q_surface_code_d3_d5_d7.zip",
                   "license": "CC BY 4.0",
                   "archive_bytes": args.size,
                   "retrieval": "HTTP byte-range reads; archive and raw event streams not saved"},
        "method": {"statistic": "count of detector events per shot; centered robust z score of rolling mean",
                   "rolling_window_shots": WINDOW, "candidate_threshold_z_gt": THRESHOLD_Z,
                   "merge_gap_shots": MERGE_SHOTS,
                   "strong_candidate_threshold_z_gt": 8.0,
                   "shuffled_control": "one deterministic permutation of each run's shot counts"},
        "order_status": "assumed acquisition order; archive README does not confirm shot order",
        "coverage": {"runs": len(results), "shots": sum(r["shots"] for r in results),
                     "exposure_cycles": cycles,
                     "median_lag1_fisher_z": float(np.median(lagz)) if len(lagz) else None,
                     "runs_with_positive_lag1_fisher_z_gt_2": int(np.sum(lagz > 2)),
                     "candidate_events": events_n,
                     "strong_candidates_z_gt_8": sum(r["strong_candidate_count_z_gt_8"] for r in results),
                     "shuffled_control_candidate_events": shuffled_n},
        "events": all_events,
        "per_run": [{k: v for k, v in run.items() if k != "events"} for run in results],
        "elapsed_seconds": time.perf_counter() - started,
        "limits": [
            "Count scan does not reproduce the paper's spatial/fault classifier or event likelihood fit.",
            "Shot ordering is assumed for this scan; temporal correlations are a consistency check, not proof of acquisition order.",
            "The shuffled control is one permutation per run and is a diagnostic, not a full null distribution.",
            "Candidate events are syndrome anomalies, not confirmed radiation impacts.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out.resolve()), "coverage": summary["coverage"],
                      "elapsed_seconds": summary["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
