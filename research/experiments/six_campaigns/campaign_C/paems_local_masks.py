"""Create local PAEMS burst and matched-control exclusion masks.

Only event windows, masks and aggregate activity summaries leave the raw-data
directory. The input is a Stim circuit plus a b8 detection-event stream recorded
in acquisition order. Adapt export locally if PAEMS uses another native format.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

import numpy as np


def merge(ranges):
    out = []
    for a, b in sorted((int(a), int(b)) for a, b in ranges if b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def complement(ranges, lo, hi):
    out, cur = [], lo
    for a, b in merge((max(lo, a), min(hi, b)) for a, b in ranges):
        if cur < a:
            out.append([cur, a])
        cur = max(cur, b)
    if cur < hi:
        out.append([cur, hi])
    return out


def random_matched(ranges, blocked, lo, hi, seed):
    rng = random.Random(seed)
    pieces = [b - a for a, b in ranges]
    occupied = merge(blocked)
    chosen = []
    # Place long controls first; this reduces avoidable placement failures.
    for length in sorted(pieces, reverse=True):
        candidates = hi - lo - length + 1
        placed = False
        for _ in range(min(20000, max(1000, candidates * 2))):
            a = rng.randint(lo, hi - length)
            b = a + length
            if all(b <= x or a >= y for x, y in occupied + chosen):
                chosen.append([a, b])
                placed = True
                break
        if not placed:
            raise RuntimeError("Could not place all matched random windows in the training period")
    return merge(chosen)


def ranges_from_mask(mask):
    ix = np.flatnonzero(mask)
    if len(ix) == 0:
        return []
    breaks = np.flatnonzero(np.diff(ix) > 1)
    starts = np.r_[ix[0], ix[breaks + 1]]
    ends = np.r_[ix[breaks] + 1, ix[-1] + 1]
    return [[int(a), int(b)] for a, b in zip(starts, ends)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--breakwater-src", type=Path, required=True)
    ap.add_argument("--circuit", type=Path, required=True)
    ap.add_argument("--events-b8", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--chunk-shots", type=int, default=20000)
    ap.add_argument("--calibration-shots", type=int, default=20000)
    ap.add_argument("--train-fraction", type=float, default=0.8)
    ap.add_argument("--activity-quantile", type=float, default=0.99)
    ap.add_argument("--margin-rounds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--z-threshold", type=float, default=8.0)
    args = ap.parse_args()
    if not (0.5 <= args.train_fraction < 1):
        raise ValueError("train-fraction must be in [0.5, 1)")
    if not (0.5 < args.activity_quantile < 1):
        raise ValueError("activity-quantile must be in (0.5, 1)")
    sys.path.insert(0, str(args.breakwater_src.resolve()))
    import stim
    from breakwater_qec.burst_fit import BurstFinder, DetectorGrid, FitConfig, iter_b8

    circuit = stim.Circuit.from_file(str(args.circuit))
    grid = DetectorGrid.from_circuit(circuit)
    rec_bytes = (circuit.num_detectors + 7) // 8
    nbytes = args.events_b8.stat().st_size
    if rec_bytes == 0 or nbytes % rec_bytes:
        raise ValueError("b8 file size is not a whole number of detector records")
    shots = nbytes // rec_bytes
    rounds_total = shots * grid.rounds
    train_end = int(rounds_total * args.train_fraction)
    finder = BurstFinder(grid, FitConfig(calibration_shots=args.calibration_shots,
                                         z_threshold=args.z_threshold))
    activity_hist = np.zeros(grid.index.shape[1] + 1, dtype=np.int64)
    activity_offset = 0
    for det in iter_b8(args.events_b8, circuit.num_detectors, args.chunk_shots):
        per_round = finder._grid(det).sum(axis=1).astype(np.int64)
        keep = max(0, min(len(per_round), train_end - activity_offset))
        if keep:
            activity_hist += np.bincount(per_round[:keep], minlength=len(activity_hist))
        activity_offset += len(per_round)
        finder.feed(det)
    events = finder.finish()
    event_ranges = merge((max(0, e.start - args.margin_rounds),
                          min(rounds_total, e.end + 1 + args.margin_rounds)) for e in events)
    train_bursts = merge((max(0, a), min(train_end, b)) for a, b in event_ranges if a < train_end)
    train_random = random_matched(train_bursts, event_ranges, 0, train_end, args.seed) if train_bursts else []
    total = int(activity_hist.sum())
    cumulative = np.cumsum(activity_hist)
    target = max(0, int(math.ceil(total * (1 - args.activity_quantile))))
    threshold = int(np.searchsorted(cumulative, total - target, side="left")) if target else len(activity_hist)

    # Second streaming pass: thresholded per-round activity is emitted as intervals,
    # keeping memory independent of the raw acquisition length.
    high_ranges, offset, open_start, previous = [], 0, None, None
    for det in iter_b8(args.events_b8, circuit.num_detectors, args.chunk_shots):
        per_round = finder._grid(det).sum(axis=1)
        selected = per_round > threshold
        if threshold == 0:
            selected = per_round > 0
        ids = np.flatnonzero(selected)
        for k in ids:
            r = offset + int(k)
            if open_start is None:
                open_start = r
            elif r > previous + 1:
                high_ranges.append([open_start, previous + 1])
                open_start = r
            previous = r
        # Close only when a quiet round follows; adjacent chunks can join.
        if open_start is not None:
            last_selected = int(ids[-1]) if len(ids) else -1
            if last_selected < len(selected) - 1:
                high_ranges.append([open_start, offset + last_selected + 1])
                open_start, previous = None, None
        offset += len(selected)
    if open_start is not None:
        high_ranges.append([open_start, rounds_total])
    high_ranges = merge((max(0, a), min(train_end, b)) for a, b in high_ranges if a < train_end)

    args.out.mkdir(parents=True, exist_ok=True)
    windows_path = args.out / "windows.csv"
    with windows_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "start_round_in_stream", "end_round_exclusive", "split"])
        for label, ranges in (("B_burst_exclusion", train_bursts),
                              ("C_random_matched_exclusion", train_random),
                              ("D_high_activity_exclusion", high_ranges),
                              ("holdout_burst", event_ranges)):
            for a, b in ranges:
                split = "train" if b <= train_end else "holdout" if a >= train_end else "crosses_split"
                w.writerow([label, a, b, split])

    def length(ranges):
        return sum(b - a for a, b in ranges)
    result = {
        "format": "breakwater.paems_masks/1",
        "circuit_file": str(args.circuit.resolve()),
        "events_file": str(args.events_b8.resolve()),
        "events_size_bytes": nbytes,
        "shots": shots,
        "detectors": circuit.num_detectors,
        "rounds_per_shot": grid.rounds,
        "stream_rounds": rounds_total,
        "train_range": [0, train_end],
        "holdout_range": [train_end, rounds_total],
        "seed": args.seed,
        "detector_threshold_z": args.z_threshold,
        "activity_threshold_count": threshold,
        "candidate_event_count": len(events),
        "events": [{"start": e.start, "end": e.end, "peak_z": e.peak_z,
                    "tau_rounds": e.tau_rounds, "centre": e.centre,
                    "length": e.length, "affected_detectors": e.affected,
                    "fit_r2": e.fit_r2} for e in events],
        "excluded_train_rounds": {
            "A_original": 0,
            "B_burst_windows": length(train_bursts),
            "C_random_matched": length(train_random),
            "D_high_activity": length(high_ranges),
        },
        "holdout_burst_rounds": length(merge((max(train_end, a), b) for a, b in event_ranges if b > train_end)),
        "activity_histogram": activity_hist.tolist(),
        "outputs": ["windows.csv"],
        "privacy": "Raw detections stay local; only these masks and aggregate summaries are written.",
        "limits": ["The local lab must map exclusion masks to its own qubit/coupler fitting pipeline.",
                   "Run only when stored shot order represents acquisition order.",
                   "High-activity control is a per-round global detector-count quantile."]
    }
    (args.out / "mask_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
