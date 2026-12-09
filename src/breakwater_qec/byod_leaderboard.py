"""Conservative seeded leaderboard for public-test replay previews."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .byod import Replay, _bootstrap


def submission_counts(replay, prediction_file, selected_events):
    known, unknown, trigger = replay.outcomes(prediction_file)
    out = []
    for ev in selected_events:
        k, u = known[:, ev], unknown[:, ev]
        row = dict(
            event=ev,
            accepted_failures=k.sum(axis=(0, 2, 4)).tolist(),
            unknown=u.sum(axis=(0, 2, 4)).tolist(),
            expected_per_profile_arm=k.shape[0] * k.shape[2] * k.shape[4],
        )
        if trigger is not None:
            row["triggered"] = trigger[:, ev].sum(axis=(0, 2, 4)).tolist()
        out.append(row)
    return out


def _bounded_ints(value, shape, max_count):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x > max_count):
        raise ValueError("seeded count table has invalid shape or counts")
    return x.astype(np.int64)


def leaderboard(replay, seed_data, extra=None):
    if seed_data["schema"] != "breakwater-byod-seeded-raw-v1" or seed_data["dataset_id"] != replay.dataset_id:
        raise ValueError("seeded leaderboard does not identify this exact replay")
    if (
        seed_data["events_total"] != replay.shape[0]
        or seed_data["profiles"] != replay.meta["profiles"]
        or seed_data["records_sha256"] != replay.records_sha256
    ):
        raise ValueError("leaderboard metadata does not match replay")
    seed = seed_data["public_seed"]
    ev = seed_data["selected_events"]
    if type(seed) is not int or seed < 0 or not isinstance(ev, list) or not 2 <= len(ev) <= replay.shape[0]:
        raise ValueError("malformed public seed or event list")
    regenerated = sorted(np.random.default_rng(seed).choice(replay.shape[0], len(ev), replace=False).tolist())
    if ev != regenerated:
        raise ValueError("leaderboard event selection doesn't match its public seed")
    _, profiles, onset, arms, shots = replay.shape
    cell = 2 * onset * shots
    if seed_data["records_per_event"] != profiles * arms * cell:
        raise ValueError("leaderboard count denominator does not match replay")
    all_results = dict(seed_data["method_results"])
    for name, path in (extra or {}).items():
        if not name or name in all_results:
            raise ValueError("duplicate or empty submission name")
        all_results[name] = submission_counts(replay, path, ev)
    if not all_results:
        raise ValueError("seeded leaderboard has no submissions")

    counts = {}
    for name, rows in all_results.items():
        if [r["event"] for r in rows] != ev or any(r["expected_per_profile_arm"] != cell for r in rows):
            raise ValueError(f"{name}: not the complete ordered public event cohort")
        fail = np.stack([_bounded_ints(r["accepted_failures"], (profiles, arms), cell) for r in rows])
        unknown = np.stack([_bounded_ints(r["unknown"], (profiles, arms), cell) for r in rows])
        if (fail + unknown > cell).any():
            raise ValueError(f"{name}: incompatible accepted and unknown counts")
        counts[name] = fail, unknown

    cohort_full = replay.shape[0] * profiles * arms * cell
    cohort_used = len(ev) * profiles * arms * cell
    rows = []
    for name, (fail, unknown) in counts.items():
        total = int(fail.sum())
        inside_unknown = int(unknown.sum())
        scoped = {}
        for key, cs in (("burst", slice(1, 3)), ("nominal_quiet", slice(0, 1))):
            f, u = fail[:, :, cs], unknown[:, :, cs]
            n = f.size * cell
            l, pend = int(f.sum()), int(u.sum())
            scoped[key] = dict(
                n=n, accepted_failures=l, unknown=pend, identification_interval=[l / n, (l + pend) / n]
            )
        if not inside_unknown:
            # Illustrate event-level sampling uncertainty; no significance claim from rank.
            groups = fail[:, :, 1:].mean(axis=(1, 2)) / cell
            radius = _bootstrap(np.column_stack((groups, groups)), 10_000, 911419)
            risk = float(groups.mean())
            scoped["burst"]["event_bootstrap_95_interval"] = [
                max(0.0, risk - radius),
                min(1.0, risk + radius),
            ]
        rows.append(
            dict(
                method=name,
                rank=None,
                status="matched_cohort_complete" if not inside_unknown else "partial_unranked",
                scoped=scoped,
                full_fixture_rank_eligible=(inside_unknown == 0 and cohort_used == cohort_full),
                full_fixture_identification_interval=[
                    total / cohort_full,
                    (total + inside_unknown + cohort_full - cohort_used) / cohort_full,
                ],
            )
        )
    rows.sort(
        key=lambda x: (
            x["status"] != "matched_cohort_complete",
            x["scoped"]["burst"]["identification_interval"][0],
            x["method"],
        )
    )
    ordered = [r for r in rows if r["status"] == "matched_cohort_complete"]
    for i, row in enumerate(ordered):
        failures = row["scoped"]["burst"]["accepted_failures"]
        row["rank"] = (
            ordered[i - 1]["rank"]
            if i and failures == ordered[i - 1]["scoped"]["burst"]["accepted_failures"]
            else i + 1
        )
    pair_names, deltas = [], []
    for i, newer in enumerate(ordered):
        nm = newer["method"]
        for earlier in ordered[i + 1 :]:
            em = earlier["method"]
            d = (counts[nm][0][:, :, 1:] - counts[em][0][:, :, 1:]).mean(axis=(1, 2)) / cell
            pair_names.append((nm, em))
            deltas.append(d)
    comparisons = []
    if deltas:
        d = np.column_stack(deltas)
        radius = _bootstrap(np.stack((d, d), axis=-1), 10_000, 911419)
        for (a, b), delta in zip(pair_names, d.mean(axis=0)):
            comparisons.append(
                dict(
                    method=a,
                    reference=b,
                    risk_difference=float(delta),
                    simultaneous_95_interval=[max(-1.0, delta - radius), min(1.0, delta + radius)],
                )
            )
    return dict(
        schema="breakwater-byod-seeded-leaderboard-v1",
        dataset_id=replay.dataset_id,
        status=(
            "synthetic_public_full_fixture"
            if cohort_used == cohort_full
            else "synthetic_public_test_seed_preview"
        ),
        public_seed=seed,
        selected_events=ev,
        full_fixture_n=cohort_full,
        leaderboard_records_n=cohort_used,
        matched_complete_pairwise=comparisons,
        untested_full_fixture_records_n=cohort_full - cohort_used,
        rows=rows,
        sort_rule="Stratified equal-weight burst risk; lower is better; no rank for any in-cohort abstention.",
        caution="Not blind, not hardware validation, and not evidence that ranked differences are resolved.",
    )


def cli(args):
    r = Replay(args.replay)
    path = args.results or args.replay / (
        "preview_baselines.json" if args.preview else "seeded_baselines.json"
    )
    baseline = json.loads(path.read_text(encoding="utf-8"))
    extra = {}
    for raw in args.submission:
        name, sep, val = raw.partition("=")
        if not sep or not name or not val or name in extra:
            raise ValueError("--submission must be unique NAME=predictions.npz")
        extra[name] = Path(val)
    print(json.dumps(leaderboard(r, baseline, extra), indent=2, allow_nan=False))
    return 0


def register(sub, action):
    p = sub.add_parser("byod-leaderboard", help="seeded matched-cohort Mitten decoder comparison")
    p.add_argument("replay", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--results", type=Path, help="defaults to seeded_baselines.json inside replay")
    mode.add_argument("--preview", action="store_true", help="use the frozen eight-event smoke cohort")
    p.add_argument(
        "--submission",
        action="append",
        default=[],
        metavar="NAME=NPZ",
        help="compare a local prediction artifact on the same prepared public cohort",
    )
    p.set_defaults(func=action(cli))
