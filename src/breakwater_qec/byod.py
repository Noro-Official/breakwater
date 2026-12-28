"""Syndrome-only replay and paired scoring for the Mitten BYOD benchmark."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

_AXES = ["event", "profile", "onset block", "arm", "shot", "packed byte"]
_BASIS = ("X", "Z")
_MAX_STORE = 256 * 1024**2


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _npz(source):
    # Refuse archives with object data, nested members, duplicate aliases or excessive
    # uncompressed size. Nothing from a submission is deserialized as Python objects.
    with zipfile.ZipFile(source) as z:
        members = z.infolist()
        allowed_names = {
            "X",
            "Z",
            "dataset_id",
            "observables",
            *(f"{basis}_{kind}" for basis in _BASIS for kind in ("pred", "accept", "trigger")),
        }
        names = [m.filename for m in members]
        if (
            len(names) != len(set(names))
            or len(names) > 9
            or any(not n.endswith(".npy") or n[:-4] not in allowed_names for n in names)
        ):
            raise ValueError("invalid NPZ member names")
        if sum(m.file_size for m in members) > _MAX_STORE:
            raise ValueError("NPZ exceeds uncompressed size limit")
    if hasattr(source, "seek"):
        source.seek(0)
    with np.load(source, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def _text_scalar(z, key):
    if key not in z or z[key].shape != () or z[key].dtype.kind != "U":
        raise ValueError(f"{key} must be a scalar Unicode array")
    return str(z[key].item())


def _bits(z, key, shape):
    if key not in z:
        raise ValueError(f"missing {key}")
    a = z[key]
    if a.shape != shape or a.dtype.kind not in "bui" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{key} must be a binary integer or bool array with shape {shape}")
    return a.astype(bool, copy=False)


class Replay:
    def __init__(self, directory: Path):
        raw = (directory / "format.json").read_bytes()
        self.meta = json.loads(raw)
        m = self.meta
        if m["axes"] != _AXES or tuple(m["basis"]) != _BASIS or m["bitorder"] != "little":
            raise ValueError("unsupported replay axes, basis, or bit order")
        for name in ("profiles", "onset", "arms"):
            v = m[name]
            if (
                not isinstance(v, list)
                or not v
                or any(not isinstance(x, str) or not x for x in v)
                or len(set(v)) != len(v)
            ):
                raise ValueError(f"invalid {name} labels")
        if m["arms"] != ["background only", "earlier layout", "newer layout"]:
            raise ValueError("unexpected arm order")
        self.detectors, self.observables = m["detectors"], m["observables"]
        if any(type(i) is not int or not 1 <= i <= 100_000 for i in (self.detectors, self.observables)):
            raise ValueError("invalid bit dimensions")
        path = directory / "records.npz"
        self.records_sha256 = _sha(path.read_bytes())
        self.dataset_id = _sha(("breakwater-byod-v1:" + _sha(raw) + ":" + self.records_sha256).encode())
        packed = _npz(path)
        if set(packed) != set(_BASIS):
            raise ValueError("records must contain X and Z only")
        expected_tail = (len(m["profiles"]), len(m["onset"]), 3)
        end = self.detectors + self.observables
        self.full = {}
        self.perm = {}
        for b in _BASIS:
            x = packed[b]
            if (
                x.ndim != 6
                or x.dtype != np.uint8
                or x.shape[1:4] != expected_tail
                or x.shape[-1] != (end + 7) // 8
                or x.shape[0] < 2
                or x.shape[-2] < 1
            ):
                raise ValueError(f"invalid packed {b} records shape or dtype")
            if x.shape != packed["X"].shape:
                raise ValueError("basis arms must have identical paired shapes")
            if x.size * 8 > _MAX_STORE // 2:
                raise ValueError("unpacked replay exceeds memory limit")
            self.full[b] = np.unpackbits(x, axis=-1, count=end, bitorder="little")
            rows = int(np.prod(x.shape[:-1]))
            # Hash ordering is reproducible regardless of NumPy RNG version, but deliberately
            # is not a security boundary. Split the score archive off when holding a blind run.
            salt = bytes.fromhex(self.dataset_id) + b.encode()
            self.perm[b] = np.array(
                sorted(
                    range(rows), key=lambda i: (hashlib.sha256(salt + i.to_bytes(8, "little")).digest(), i)
                ),
                dtype=np.intp,
            )
        self.shape = self.full["X"].shape[:-1]

    def describe(self):
        return dict(
            dataset_id=self.dataset_id,
            records_sha256=self.records_sha256,
            protocol_sha256=self.meta.get("protocol_sha256"),
            independent_events=self.shape[0],
            profiles=self.meta["profiles"],
            onset=self.meta["onset"],
            arms=self.meta["arms"],
            rows_per_basis=int(np.prod(self.shape)),
            shots_per_cell=self.shape[-1],
            detectors=self.detectors,
            observables=self.observables,
        )

    def decoder_inputs(self):
        return {
            b: self.full[b].reshape(-1, self.detectors + self.observables)[self.perm[b], : self.detectors]
            for b in _BASIS
        } | {"dataset_id": self.dataset_id, "observables": self.observables}

    def outcomes(self, archive):
        z = _npz(archive)
        if _text_scalar(z, "dataset_id") != self.dataset_id:
            raise ValueError("predictions were not bound to this replay's dataset_id")
        if set(z) - {"dataset_id", *(f"{b}_{s}" for b in _BASIS for s in ("pred", "accept", "trigger"))}:
            raise ValueError("unexpected predictions key")
        if any(f"{b}_trigger" in z for b in _BASIS) != all(f"{b}_trigger" in z for b in _BASIS):
            raise ValueError("trigger flags must be supplied for both bases or neither")
        known, unknown, trigger = [], [], []
        for b in _BASIS:
            p = self.perm[b]
            given = _bits(z, b + "_pred", (len(p), self.observables))
            accepted = _bits(z, b + "_accept", (len(p),)) if b + "_accept" in z else np.ones(len(p), bool)
            labels = self.full[b].reshape(len(p), -1)[p, self.detectors :]
            info = np.empty(len(p), dtype=bool)
            deferred = np.empty(len(p), dtype=bool)
            info[p] = (given != labels).any(axis=1) & accepted
            deferred[p] = ~accepted
            known.append(info.reshape(self.shape))
            unknown.append(deferred.reshape(self.shape))
            if b + "_trigger" in z:
                gates = np.empty(len(p), dtype=bool)
                gates[p] = _bits(z, b + "_trigger", (len(p),))
                trigger.append(gates.reshape(self.shape))
        return np.array(known), np.array(unknown), np.array(trigger) if trigger else None


def _group(known, unknown, trigger):
    n, failed, pending = int(known.size), int(known.sum()), int(unknown.sum())
    row = dict(
        records=n,
        accepted=n - pending,
        undecoded=pending,
        accepted_failures=failed,
        accepted_only_rate=failed / (n - pending) if n > pending else None,
        failure_identification_interval=[failed / n, (failed + pending) / n],
    )
    if trigger is not None:
        row.update(triggered=int(trigger.sum()), trigger_rate=float(trigger.mean()))
    return row


def _bootstrap(bounds: np.ndarray, reps: int, seed: int):
    rng = np.random.default_rng(seed)
    means = bounds.mean(axis=0)
    maxdev: list[float] = []
    for start in range(0, reps, 256):
        idx = rng.integers(len(bounds), size=(min(256, reps - start), len(bounds)))
        delta = abs(bounds[idx].mean(axis=1) - means)
        maxdev.extend(delta.max(axis=tuple(range(1, delta.ndim))))
    return float(np.quantile(maxdev, 0.95))


def score(replay: Replay, predictions, reference=None, reps: int = 10000, seed: int = 86171):
    if not 200 <= reps <= 100_000 or seed < 0:
        raise ValueError("bootstrap reps must be in 200..100000 and seed must be nonnegative")
    known, unknown, trigger = replay.outcomes(predictions)
    lo = known.mean(axis=(0, 5))
    hi = (known | unknown).mean(axis=(0, 5))
    # Whole event is the resampling unit; use common draws across all paired endpoints.
    labels = []
    contrasts = []
    out = dict(
        schema="breakwater-byod-score-v1",
        **replay.describe(),
        bootstrap={
            "replicates": reps,
            "seed": seed,
            "level": 0.95,
            "unit": "event",
            "method": "simultaneous max absolute bootstrap deviation of both identification endpoints",
        },
        caveat="Intervals describe this simulated cohort, not hardware rates or unseen burst models.",
        rates=[],
        contrasts=[],
    )
    if reference is not None:
        r_known, r_unknown, r_trigger = replay.outcomes(reference)
        r_lo = r_known.mean(axis=(0, 5))
        r_hi = (r_known | r_unknown).mean(axis=(0, 5))
    for p, profile in enumerate(replay.meta["profiles"]):
        for t, onset in enumerate(replay.meta["onset"]):
            labels.append(dict(kind="newer minus earlier", profile=profile, onset=onset))
            contrasts.append(
                np.column_stack((lo[:, p, t, 2] - hi[:, p, t, 1], hi[:, p, t, 2] - lo[:, p, t, 1]))
            )
            for a, arm in enumerate(replay.meta["arms"]):
                k = np.s_[:, :, p, t, a, :]
                row = dict(
                    profile=profile,
                    onset=onset,
                    arm=arm,
                    **_group(known[k], unknown[k], None if trigger is None else trigger[k]),
                )
                if reference is not None:
                    row["reference"] = _group(
                        r_known[k], r_unknown[k], None if r_trigger is None else r_trigger[k]
                    )
                    labels.append(
                        dict(kind="submission minus reference", profile=profile, onset=onset, arm=arm)
                    )
                    contrasts.append(
                        np.column_stack(
                            (lo[:, p, t, a] - r_hi[:, p, t, a], hi[:, p, t, a] - r_lo[:, p, t, a])
                        )
                    )
                out["rates"].append(row)
    bounds = np.stack(contrasts, axis=1)
    radius = _bootstrap(bounds, reps, seed)
    for label, (low, high) in zip(labels, bounds.mean(axis=0)):
        out["contrasts"].append(
            dict(
                **label,
                identification_interval=[float(low), float(high)],
                simultaneous_95_enclosure=[max(-1.0, low - radius), min(1.0, high + radius)],
            )
        )
    return out


def _store_npz(path, payload):
    with path.open("xb") as f:
        np.savez_compressed(f, **payload)


def _inspect(args):
    print(json.dumps(Replay(args.replay).describe(), indent=2))
    return 0


def _export(args):
    replay = Replay(args.replay)
    _store_npz(args.out, replay.decoder_inputs())
    return 0


def _smoke(args):
    z = _npz(args.inputs)
    if set(z) != {"dataset_id", "observables", *_BASIS}:
        raise ValueError("invalid decoder input keys")
    k = z["observables"]
    if k.shape != () or k.dtype.kind not in "iu" or not 1 <= int(k) <= 100_000:
        raise ValueError("invalid observable count")
    if any(z[b].ndim != 2 or not len(z[b]) or len(z[b]) * int(k) > _MAX_STORE for b in _BASIS):
        raise ValueError("invalid detector shape or excessive output size")
    ret = {b + "_pred": np.zeros((len(z[b]), int(k)), np.uint8) for b in _BASIS}
    ret["dataset_id"] = _text_scalar(z, "dataset_id")
    _store_npz(args.out, ret)
    return 0


def _score(args):
    result = score(Replay(args.replay), args.predictions, args.reference, args.bootstrap, args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def _action(function):
    def run(args):
        try:
            return function(args)
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as e:
            import sys

            print(f"BYOD: {e}", file=sys.stderr)
            return 2

    return run


def register(sub):
    """Register the BYOD tools under the existing bench namespace."""
    from .byod_decoders import register as register_decoders
    from .byod_leaderboard import register as register_leaderboard

    register_leaderboard(sub, _action)
    register_decoders(sub, _action)
    for verb, fn, help_text in (
        ("inspect", _inspect, "inspect replay dimensions and hashes"),
        ("export", _export, "export detector bits in shuffled order without labels"),
        ("smoke", _smoke, "produce an all-zero plumbing test, not a benchmark baseline"),
        ("score", _score, "score predictions with abstention bounds and paired intervals"),
    ):
        p = sub.add_parser("byod-" + verb, help=help_text)
        if verb != "smoke":
            p.add_argument("replay", type=Path, help="directory containing format.json and records.npz")
        if verb == "smoke":
            p.add_argument("inputs", type=Path, help="detector-only inputs NPZ")
        if verb in ("smoke", "export"):
            p.add_argument("out", type=Path, help="new output NPZ (won't overwrite)")
        if verb == "score":
            p.add_argument("predictions", type=Path)
            p.add_argument(
                "--reference", type=Path, help="score comparison against a second aligned submission"
            )
            p.add_argument("--bootstrap", type=int, default=10_000)
            p.add_argument("--seed", type=int, default=86171)
        p.set_defaults(func=_action(fn))
