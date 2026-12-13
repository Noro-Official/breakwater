"""Score logical predictions by compatible evaluation strata.

Input labels CSV columns: record_id,split,profile_id,true_logical.
Predictions CSV columns: record_id,predicted_logical,runtime_ms.
The same record IDs must appear once in each file. Use only on an organizer-side
held-out copy for final scores; never publish labels or hidden record IDs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(errors, n, z=1.959963984540054):
    if n == 0:
        return None, None
    p = errors / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap(values, split, profile, replicates=2000, seed=20261212):
    groups = defaultdict(list)
    for fail, runtime, cluster in values:
        groups[cluster].append(fail)
    keys = sorted(groups)
    if not keys:
        return None
    salt = sum(ord(c) for c in f"{split}|{profile}")
    rng = random.Random(seed + salt)
    rates = []
    for _ in range(replicates):
        errors = n = 0
        for _ in keys:
            block = groups[keys[rng.randrange(len(keys))]]
            errors += sum(block)
            n += len(block)
        rates.append(errors / n if n else 0.0)
    rates.sort()
    return [rates[int(0.025 * (replicates - 1))], rates[int(0.975 * (replicates - 1))]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--efficiency-budget-ms", type=float, default=1.0)
    args = ap.parse_args()
    labels, preds = read_csv(args.labels), read_csv(args.predictions)
    lmap = {r["record_id"]: r for r in labels}
    pmap = {r["record_id"]: r for r in preds}
    if len(lmap) != len(labels) or len(pmap) != len(preds):
        raise ValueError("record_id must be unique in each CSV")
    if lmap.keys() != pmap.keys():
        raise ValueError("labels and predictions must contain exactly the same record IDs")
    strata = defaultdict(list)
    for rid, label in lmap.items():
        pred = pmap[rid]
        truth = label["true_logical"]
        guess = pred["predicted_logical"]
        if not truth or not guess:
            raise ValueError(f"empty logical bit string for record {rid}")
        if len(truth) != len(guess):
            raise ValueError(f"logical prediction width mismatch for record {rid}")
        runtime = float(pred["runtime_ms"]) if pred.get("runtime_ms", "") else None
        key = (label.get("split", "unspecified"), label.get("profile_id", "unspecified"))
        fail = int(sum(a != b for a, b in zip(truth, guess)) > 0)
        cluster = label.get("block_id", "") or rid
        strata[key].append((fail, runtime, cluster))

    report = {
        "format": "breakwater.challenge_score/1",
        "metrics": "logical-record failure rate, independent-record Wilson interval, cluster-bootstrap interval, runtime distribution",
        "efficiency_budget_ms": args.efficiency_budget_ms,
        "bootstrap_replicates": 2000,
        "strata": [],
        "global_winner": None,
        "provenance_label": "organizer_scored; author review/submission must be tracked separately",
    }
    for (split, profile), values in sorted(strata.items()):
        errors = sum(int(fail) for fail, _, _ in values)
        lo, hi = wilson(errors, len(values))
        block_ci = cluster_bootstrap(values, split, profile)
        runtimes = sorted(t for _, t, _ in values if t is not None)
        efficient = [(fail, t) for fail, t, _ in values if t is not None and t <= args.efficiency_budget_ms]
        report["strata"].append({
            "split": split,
            "profile_id": profile,
            "records": len(values),
            "logical_failures": errors,
            "failure_rate": errors / len(values),
            "failure_rate_wilson95_independent_records": [lo, hi],
            "failure_rate_cluster_bootstrap95": block_ci,
            "runtime_median_ms": statistics.median(runtimes) if runtimes else None,
            "runtime_p95_ms": runtimes[min(len(runtimes) - 1, math.ceil(0.95 * len(runtimes)) - 1)] if runtimes else None,
            "records_within_efficiency_budget": len(efficient),
            "failure_rate_within_efficiency_budget": sum(int(fail) for fail, runtime, _cluster in values
                                                          if runtime is not None and runtime <= args.efficiency_budget_ms)
                                                          / len(efficient) if efficient else None,
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
