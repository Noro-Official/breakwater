"""Run decoders on the Mitten BYOD replay: BP+OSD, BP+LSD or your own, on the same records, with timing.

Every decoder here gets what the bundled ldpc BP+OSD-0 baseline gets: the quiet detector error model of the
nominal circuit for the record's memory basis, projected onto the 600 matching-basis detectors, with
identical columns merged. It never sees labels, layout, profile, onset or event.

Decoders are named by a spec string:

    "bposd"                      ldpc BpOsdDecoder, minimum-sum BP, 8 iterations, OSD-0 (the bundled baseline)
    "bplsd"                      ldpc BpLsdDecoder, minimum-sum BP, 32 iterations, LSD-0, one bit per step
                                 (the fast default)
    "bplsd,max_iter=1000"        options after commas: max_iter, osd_order / lsd_order, bits_per_step,
                                 ms_scaling_factor, schedule
    "package.module:attr"        your own factory, called as factory(H, priors) with H a scipy CSC check
                                 matrix (detectors x error columns) and priors the column probabilities;
                                 it returns an object whose decode(syndrome) gives an error vector, which
                                 is ldpc's own convention

A returned correction whose syndrome does not match the record is not scored as a failure or a success: the
record is marked unaccepted (an abstention), as the bundled baseline does.

LSD-0 is the default decoder, following advice from Timo Hillmann (RWTH Aachen University): use LSD-0 with
few BP iterations for speed and with many for accuracy. On this replay LSD-0 and OSD-0 give the same
correction at equal BP iterations, and LSD-0 is faster. 32 iterations is the fast setting because 8 or fewer
make minimum-sum BP swing on this code; use max_iter=1000 for accuracy.

Output per decoder is a predictions NPZ that `byod-score` and `byod-leaderboard --submission` read, plus one
timing JSON with per-record decode times (decode() call only), split by arm.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from .byod import _BASIS, Replay, _store_npz

PREVIEW_SEED = 20261208
_CHUNK = 128
_PARTS = ("pred", "accept", "seconds", "converged")
_BUILTIN = ("bposd", "bplsd")
_DEFAULT_ITER = {"bposd": 8, "bplsd": 32}
_INT_OPTIONS = ("max_iter", "osd_order", "lsd_order", "bits_per_step")
_FLOAT_OPTIONS = ("ms_scaling_factor",)
_STR_OPTIONS = ("schedule",)


def matching_basis_detectors(basis: str, detectors: int, rounds: int = 4) -> np.ndarray:
    """Indices of the detectors of the record's own basis: the first-round checks of that basis, both check
    types in the middle rounds (keeping that basis), and the final data parity."""
    blocks = [basis] + ["X", "Z"] * (rounds - 1) + [basis]
    if detectors % len(blocks):
        raise ValueError(f"{detectors} detectors do not split into {len(blocks)} equal blocks")
    m = detectors // len(blocks)
    return np.array([i * m + j for i, b in enumerate(blocks) if b == basis for j in range(m)], np.int64)


def quiet_model(circuit, keep: np.ndarray, observables: int):
    """Check matrix H (kept detectors x merged error columns), logical matrix L and column priors of the
    quiet circuit's detector error model, merged exactly as the bundled baseline merges them."""
    from scipy.sparse import csc_matrix  # noqa: PLC0415

    where = {int(x): j for j, x in enumerate(keep)}
    terms: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for inst in circuit.detector_error_model().flattened():
        if inst.type != "error":
            continue
        dets: set[int] = set()
        obs: set[int] = set()
        for t in inst.targets_copy():
            if t.is_relative_detector_id() and t.val in where:
                dets ^= {where[t.val]}
            elif t.is_logical_observable_id():
                obs ^= {t.val}
        if not dets:
            continue
        key = (tuple(sorted(dets)), tuple(sorted(obs)))
        p = float(inst.args_copy()[0])
        q = terms.get(key, 0.0)
        terms[key] = q + p - 2 * q * p
    keys = list(terms)
    ptr = np.cumsum([0] + [len(d) for d, _ in keys])
    rows = np.array([i for d, _ in keys for i in d], np.int32)
    H = csc_matrix((np.ones(len(rows), np.uint8), rows, ptr), shape=(len(keep), len(keys)))
    L = np.zeros((observables, len(keys)), np.uint8)
    for j, (_, oo) in enumerate(keys):
        L[list(oo), j] = 1
    return H, L, np.array([terms[k] for k in keys])


def parse_spec(spec: str) -> dict:
    """A decoder description from a spec string (see the module docstring)."""
    head, *opts = spec.split(",")
    if head in _BUILTIN:
        out: dict = {"builtin": head, "max_iter": _DEFAULT_ITER[head]}
        for opt in opts:
            k, sep, v = opt.partition("=")
            if not sep:
                raise ValueError(f"decoder option {opt!r} needs key=value")
            if head == "bplsd" and k == "osd_order":
                k = "lsd_order"
            if head == "bposd" and k == "lsd_order":
                k = "osd_order"
            if k in _INT_OPTIONS:
                out[k] = int(v)
            elif k in _FLOAT_OPTIONS:
                out[k] = float(v)
            elif k in _STR_OPTIONS:
                out[k] = v
            else:
                raise ValueError(f"unknown decoder option {k!r}")
        if out["max_iter"] < 1:
            raise ValueError("max_iter must be at least 1")
        return out
    if opts or ":" not in head:
        raise ValueError(f"decoder spec {spec!r}: use bposd, bplsd (with options) or package.module:attr")
    return {"import": head}


def build(desc: dict, H, priors):
    """An object with decode(syndrome) -> error vector, for a parsed decoder description."""
    if "import" in desc:
        mod, attr = desc["import"].split(":", 1)
        obj: Any = importlib.import_module(mod)
        for part in attr.split("."):
            obj = getattr(obj, part)
        dec = obj(H, priors)
        if not hasattr(dec, "decode"):
            raise TypeError("a decoder factory must return an object with decode(syndrome)")
        return dec
    common = dict(
        error_channel=list(priors),
        max_iter=desc["max_iter"],
        bp_method="minimum_sum",
        **{k: desc[k] for k in ("ms_scaling_factor", "schedule") if k in desc},
    )
    if desc["builtin"] == "bposd":
        from ldpc import BpOsdDecoder  # noqa: PLC0415

        order = desc.get("osd_order", 0)
        return BpOsdDecoder(H, osd_method="OSD_CS" if order else "OSD_0", osd_order=order, **common)
    from ldpc.bplsd_decoder import BpLsdDecoder  # noqa: PLC0415

    order = desc.get("lsd_order", 0)
    return BpLsdDecoder(
        H,
        lsd_method="LSD_CS" if order else "LSD_0",
        lsd_order=order,
        bits_per_step=desc.get("bits_per_step", 1),
        **common,
    )


_CACHE: dict = {}


def _worker(task):
    replay_dir, basis, detectors, observables, rows, descs = task
    key = (str(replay_dir), basis)
    if key not in _CACHE:
        import stim  # noqa: PLC0415

        circuit = stim.Circuit((Path(replay_dir) / f"memory_{basis}.stim").read_text())
        keep = matching_basis_detectors(basis, detectors)
        H, L, pri = quiet_model(circuit, keep, observables)
        _CACHE.clear()
        _CACHE[key] = keep, H, L, pri, {}
    keep, H, L, pri, decs = _CACHE[key]
    for name, desc in descs.items():
        if name not in decs:
            decs[name] = build(desc, H, pri)
    n = len(rows)
    pred = {name: np.zeros((n, observables), np.uint8) for name in descs}
    accept = {name: np.zeros(n, bool) for name in descs}
    seconds = {name: np.zeros(n) for name in descs}
    # 1 if BP converged without post-processing, 0 if not, -1 if the decoder does not say.
    converged = {name: np.full(n, -1, np.int8) for name in descs}
    for i, row in enumerate(rows):
        s = np.ascontiguousarray(row[keep], dtype=np.uint8)
        # Interleave decoders shot by shot so machine load is shared fairly between them.
        for name in descs:
            t0 = time.perf_counter()
            e = np.asarray(decs[name].decode(s), np.uint8)
            seconds[name][i] = time.perf_counter() - t0
            if hasattr(decs[name], "converge"):
                converged[name][i] = bool(decs[name].converge)
            v = np.flatnonzero(e)
            if np.array_equal(np.asarray(H[:, v].sum(axis=1)).ravel() % 2, s):
                accept[name][i] = True
                pred[name][i] = L[:, v].sum(axis=1) % 2
    return pred, accept, seconds, converged


def frozen_events(replay: Replay, count: int) -> list[int]:
    """The events the seeded leaderboard uses for a cohort of this size (all events when count is the total)."""
    m = replay.shape[0]
    if not 2 <= count <= m:
        raise ValueError(f"events must be between 2 and {m}")
    return sorted(np.random.default_rng(PREVIEW_SEED).choice(m, count, replace=False).tolist())


def run(
    replay_dir: Path,
    decoders: dict[str, str],
    events: int | None = None,
    jobs: int = 1,
    progress=None,
    checkpoint: Path | None = None,
):
    """Decode the replay's records (all, or the seeded cohort of `events` events) with each named decoder.

    Returns (archives, timing): archives maps each name to a byod predictions dict; timing holds settings,
    per-arm decode-time statistics and library versions. With `checkpoint`, each finished chunk of records
    is saved there and reused by a later run with the same replay and decoders, so a long run can resume."""
    replay = Replay(Path(replay_dir))
    descs = {name: parse_spec(spec) for name, spec in decoders.items()}
    selected = frozen_events(replay, events or replay.shape[0])
    mask = np.zeros(replay.shape, bool)
    mask[selected] = True
    arms = np.indices(replay.shape)[3].ravel()
    inputs = replay.decoder_inputs()
    tasks, where = [], []
    for b in _BASIS:
        pos = np.flatnonzero(mask.ravel()[replay.perm[b]])
        for chunk in np.array_split(pos, max(1, -(-len(pos) // _CHUNK))):
            if len(chunk):
                tasks.append(
                    (Path(replay_dir), b, replay.detectors, replay.observables, inputs[b][chunk], descs)
                )
                where.append((b, chunk))
    results: list = [None] * len(tasks)
    paths: list = [None] * len(tasks)
    resumed = 0
    if checkpoint is not None:
        checkpoint = Path(checkpoint)
        checkpoint.mkdir(parents=True, exist_ok=True)
        for k, (b, chunk) in enumerate(where):
            tag = json.dumps([replay.dataset_id, sorted(decoders.items()), b, chunk.tolist()])
            paths[k] = checkpoint / f"chunk-{hashlib.sha256(tag.encode()).hexdigest()[:20]}.npz"
            if paths[k].exists():
                with np.load(paths[k], allow_pickle=False) as z:
                    results[k] = tuple({n: z[f"{part}:{n}"] for n in descs} for part in _PARTS)
                resumed += 1
    todo = [k for k in range(len(tasks)) if results[k] is None]

    def done(k, out):
        results[k] = out
        if paths[k] is not None:
            tmp = paths[k].with_suffix(".tmp.npz")
            np.savez(tmp, **{f"{part}:{n}": d[n] for part, d in zip(_PARTS, out) for n in descs})
            tmp.replace(paths[k])
        if progress:
            progress(sum(r is not None for r in results), len(tasks))

    t0 = time.monotonic()
    if jobs > 1 and todo:
        with ProcessPoolExecutor(jobs) as pool:
            futures = {pool.submit(_worker, tasks[k]): k for k in todo}
            for f in as_completed(futures):
                done(futures[f], f.result())
    else:
        for k in todo:
            done(k, _worker(tasks[k]))
    wall = time.monotonic() - t0
    n_rows = len(replay.perm["X"])
    archives = {}
    stats = {}
    for name in descs:
        arc = {"dataset_id": np.array(replay.dataset_id)}
        per_arm: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
        conv_arm: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
        rejected = 0
        for b in _BASIS:
            full = np.zeros((n_rows, replay.observables), np.uint8)
            ok = np.zeros(n_rows, bool)
            for (bb, chunk), (pred, accept, seconds, converged) in zip(where, results):
                if bb != b:
                    continue
                full[chunk] = pred[name]
                ok[chunk] = accept[name]
                rejected += int((~accept[name]).sum())
                arm_of = arms[replay.perm[b][chunk]]
                for a in per_arm:
                    per_arm[a].append(seconds[name][arm_of == a])
                    conv_arm[a].append(converged[name][arm_of == a])
            arc[b + "_pred"] = full
            arc[b + "_accept"] = ok
        archives[name] = arc
        group = {}
        for label, sel in (("background only", [0]), ("burst", [1, 2]), ("all", [0, 1, 2])):
            t = np.concatenate([x for a in sel for x in per_arm[a]]) * 1e3
            group[label] = dict[str, Any](
                records=int(len(t)),
                mean_ms=float(t.mean()),
                median_ms=float(np.median(t)),
                p90_ms=float(np.quantile(t, 0.9)),
                p99_ms=float(np.quantile(t, 0.99)),
                max_ms=float(t.max()),
                total_s=float(t.sum() / 1e3),
            )
            c = np.concatenate([x for a in sel for x in conv_arm[a]])
            group[label]["bp_converged_fraction"] = float((c == 1).mean()) if (c >= 0).all() else None
        stats[name] = dict(spec=decoders[name], settings=descs[name], syndrome_mismatches=rejected, ms=group)
    versions: dict[str, str | None] = {}
    for pkg in ("numpy", "scipy", "stim", "ldpc", "breakwater-qec"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    timing = dict(
        schema="breakwater-byod-decode-timing-v1",
        dataset_id=replay.dataset_id,
        selected_events=selected,
        records_per_decoder=int(mask.sum()) * 2,
        jobs=jobs,
        wall_seconds=round(wall, 2),
        resumed_chunks=resumed,
        model="quiet DEM of memory_<basis>.stim on the 600 matching-basis detectors, identical columns merged",
        timing_note="Per-record time is the decode() call alone, decoders interleaved shot by shot in each "
        "worker, one decoder thread per worker.",
        decoders=stats,
        versions=versions,
    )
    return archives, timing


def _cli(args):
    import sys  # noqa: PLC0415

    decoders = {}
    for raw in args.decoder:
        name, sep, spec = raw.partition("=")
        if not sep or not name or not spec or name in decoders or "/" in name:
            raise ValueError("--decoder must be a unique NAME=SPEC")
        decoders[name] = spec
    if not decoders:
        decoders = {"lsd0": "bplsd"}
    args.out.mkdir(parents=True, exist_ok=True)
    targets = [args.out / f"{n}.npz" for n in decoders] + [args.out / "timing.json"]
    if any(p.exists() for p in targets):
        raise ValueError(f"won't overwrite existing output in {args.out}")
    events = 8 if args.preview else args.events

    def tick(k, n):
        print(f"byod-decode: {k}/{n} chunks", file=sys.stderr, flush=True)

    archives, timing = run(args.replay, decoders, events, args.jobs, tick, args.checkpoint)
    for name, arc in archives.items():
        _store_npz(args.out / f"{name}.npz", arc)
    (args.out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({n: s["ms"]["burst"] for n, s in timing["decoders"].items()}, indent=2))
    return 0


def register(sub, action):
    p = sub.add_parser(
        "byod-decode", help="run BP+OSD, BP+LSD or your own decoder on the Mitten replay, with timing"
    )
    p.add_argument("replay", type=Path)
    p.add_argument("out", type=Path, help="directory for NAME.npz predictions and timing.json")
    p.add_argument(
        "--decoder",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help="e.g. lsd0=bplsd,max_iter=1000 or mine=package.module:factory (default: lsd0=bplsd, LSD-0 with "
        "32 BP iterations)",
    )
    cohort = p.add_mutually_exclusive_group()
    cohort.add_argument("--preview", action="store_true", help="the frozen eight-event cohort")
    cohort.add_argument("--events", type=int, help="seeded cohort of this many events (default: all)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--checkpoint", type=Path, help="directory to save finished chunks in and resume from")
    p.set_defaults(func=action(_cli))
