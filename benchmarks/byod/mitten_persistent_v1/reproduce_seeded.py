
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import sys
import time

import numpy as np


SEED = 20261208
METHODS = ("ldpc_bp_osd0", "inhouse_quiet", "inhouse_single", "inhouse_expanded_population",
           "inhouse_expanded_adaptive")


def frozen_events(replay, count):
    m = replay.shape[0]
    if not 2 <= count <= m:
        raise ValueError("invalid event cohort size")
    return sorted(np.random.default_rng(SEED).choice(m, count, replace=False).tolist())


def bposd(task):
    basis, work, replaypath, n_shots = task
    from blind_burst import Blind
    import stim
    q = stim.Circuit((replaypath / f"memory_{basis}.stim").read_text())
    keep = np.array([z*120+j for z, b in enumerate([basis]+list("XZ")*3+[basis])
                     if b == basis for j in range(120)], dtype=np.int64)
    blind = Blind(q, keep)
    result = np.zeros((len(work), 60), np.uint8)
    accept = np.zeros(len(work), bool)
    for i, x in enumerate(work):
        try:
            result[i] = blind.predict(x[None, keep])[0]
        except AssertionError:  # the library returned a correction inconsistent with the syndrome
            continue
        accept[i] = True
        if (i+1) % 128 == 0:
            print(f"BP+OSD {basis}: {i+1}/{len(work)}", file=sys.stderr, flush=True)
    return result, accept


def inhouse(task):
    basis, work, replaypath, n_shots = task
    from durability import (
        MultiModel, NEW, K, PublicCode, build, add_quiet, S, profiles, detectable_vectors,
        as_columns, keys, full_xy, REV, quiet_terms, predict_fixed,
    )
    import itertools
    import stim
    code = PublicCode(NEW)
    c, slots, anc = build(code, basis, 4)
    quiet = {f: add_quiet(c, {k: v*f for k, v in S["background"].items()}) for f in (1, 3, 6)}
    q = quiet[1]
    assert q == stim.Circuit((replaypath / f"memory_{basis}.stim").read_text())
    n = q.num_detectors
    m = len(code.f.Hx)
    keep = np.array([z*m+j for z, block in enumerate([basis]+list("XZ")*3+[basis])
                     if block == basis for j in range(m)], np.int64)
    ks, maps, used = {}, {}, {}
    for r, k in itertools.product((1, 2), "XZ"):
        pts = np.asarray(profiles(anc)[k+"-mid"][0][1])
        maps[r, k] = pts
        used[r, k, 6] = [((r, k, 6), pts)]
    vec = detectable_vectors(c, slots, used)
    for rk, pts in maps.items():
        cols = as_columns(vec[(*rk, 6)], np.arange(n))[pts]
        ks[rk] = [[keys(x[:n], x[n:]) for x in row] for row in cols]
    # The same nominal newer placement is the public template catalogue for all
    # records in BOTH layout arms. No per-record condition is supplied.
    nominal = full_xy(NEW, REV, code.f)
    xy = {rk: nominal[pts] for rk, pts in maps.items()}
    qt = quiet_terms(q)
    base = MultiModel(qt, n, K, maps, ks, xy, keep, False)
    broad = MultiModel(qt, n, K, maps, ks, xy, keep, True)
    w, bias = [], []
    for f in (1, 3, 6):
        errs = quiet_terms(quiet[f])
        raw = np.array([errs.get(key, 0) for key in base.allkeys])
        p = np.clip(-np.expm1(base.H @ np.log1p(-2*raw))*.5, .00001, .49999)
        w.append(np.log(p/(1-p)))
        bias.append(np.log1p(-p).sum())
    null = (work @ np.asarray(w).T + np.asarray(bias)).max(1)
    si = base.pick(work, null)
    ex = broad.pick(work, null)
    flags = (np.full(len(work), -1), si, np.where(ex >= 0, -2, -1), ex)
    predictions = np.array([predict_fixed(m, work, t) for m, t in
                            zip((base, base, broad, broad), flags)])
    print(f"in-house {basis}: {len(work)} records per candidate", file=sys.stderr, flush=True)
    return predictions, np.asarray((flags[1] >= 0, flags[2] >= 0, flags[3] >= 0))


def run(replay_dir, count, jobs, mode):
    import breakwater_qec.byod as byod
    import importlib.metadata
    r = byod.Replay(replay_dir)
    locked = frozen_events(r, count)
    mask = np.zeros(r.shape, dtype=bool)
    mask[locked] = True
    parts = r.decoder_inputs()
    to_decode = {}
    for b in ("X", "Z"):
        pos = np.flatnonzero(mask.ravel()[r.perm[b]])
        to_decode[b] = (pos, parts[b][pos])
    results = {}
    t0 = time.monotonic()
    if mode in ("bposd", "all"):
        chunks = [(b, chunk) for b in ("X", "Z")
                  for chunk in np.array_split(to_decode[b][1], max(1, jobs//2))]
        tasks = [(b, x, replay_dir, len(x)) for b, x in chunks]
        with ProcessPoolExecutor(jobs) as p:
            fits = list(p.map(bposd, tasks))
        for b in ("X", "Z"):
            rr = [out for (ba, _), out in zip(chunks, fits) if ba == b]
            results.setdefault(METHODS[0], {})[b] = (
                np.concatenate([v[0] for v in rr]), np.concatenate([v[1] for v in rr]), None
            )
    if mode in ("inhouse", "all"):
        with ProcessPoolExecutor(2) as p:
            fits = list(p.map(inhouse, [(b, to_decode[b][1], replay_dir, len(to_decode[b][1]))
                                        for b in ("X", "Z")]))
        for b, (pred, trigger) in zip(("X", "Z"), fits):
            for j, name in enumerate(METHODS[1:]):
                results.setdefault(name, {})[b] = (
                    pred[j], np.ones(len(pred[j]), bool), None if j == 0 else trigger[j-1]
                )
    output = dict(schema="breakwater-byod-seeded-raw-v1",
                  dataset_id=r.dataset_id, records_sha256=r.records_sha256, public_seed=SEED,
                  selected_events=locked, events_total=r.shape[0],
                  records_per_event=int(np.prod(r.shape[1:])*2), profiles=r.meta["profiles"],
                  method_results={}, seconds=round(time.monotonic()-t0, 2),
                  versions={k:importlib.metadata.version(k) for k in ("numpy","stim","ldpc")})
    for name, by_basis in results.items():
        arrays = dict(dataset_id=r.dataset_id)
        for b, (pred, accept, trigger) in by_basis.items():
            idx, _ = to_decode[b]
            full = np.zeros((len(r.perm[b]), r.observables), np.uint8)
            active = np.zeros(len(full), bool)
            full[idx] = pred
            active[idx] = accept
            arrays[b+"_pred"] = full
            arrays[b+"_accept"] = active
            if trigger is not None:
                g = np.zeros(len(full), bool)
                g[idx] = trigger
                arrays[b+"_trigger"] = g
        archive = io.BytesIO()
        np.savez_compressed(archive, **arrays)
        archive.seek(0)
        known, unknown, tr = r.outcomes(archive)
        # Reader checks labels only after both predictors return. Keep event-paired identity.
        by_event = []
        for ev in locked:
            k, u = known[:, ev], unknown[:, ev]
            # profile, arm; combine both bases, onsets, and per-cell shots.
            shape = k.shape
            row = dict(event=ev, accepted_failures=k.sum(axis=(0,2,4)).tolist(),
                       unknown=u.sum(axis=(0,2,4)).tolist(),
                       expected_per_profile_arm=shape[0]*shape[2]*shape[4])
            if tr is not None:
                row["triggered"]=tr[:,ev].sum(axis=(0,2,4)).tolist()
            by_event.append(row)
        output["method_results"][name] = by_event
    return output


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay", type=Path)
    ap.add_argument("--events", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--mode", choices=("all","inhouse","bposd"), default="all")
    a = ap.parse_args()
    print(json.dumps(run(a.replay, a.events, a.jobs, a.mode), indent=2))


if __name__ == "__main__":
    main()
