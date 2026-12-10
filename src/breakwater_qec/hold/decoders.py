"""Decoders under the held schedule: run PyMatching, BP+OSD or your own decoder on held and standard CNOTs.

The hold changes the circuit a decoder sees: a longer ZZ merge, and a burst that has mostly decayed by the
XX merge. This module samples the same bursts under both schedules and hands every decoder the same
detection events, so decoders can be compared with and without the hold, and the hold can be judged under
each decoder.

Decoders use Breakwater's plug-in interface (`breakwater_qec.decoders`): built-ins "D0" (PyMatching on the
background error model, burst-unaware, as in the paper), "F" (PyMatching told the realised burst: an oracle
reference, never deployable) and "BPOSD" (BP+OSD from the `ldpc` package on the background error model),
or your own as a sinter-style object, a factory taking a stim.DetectorErrorModel and returning an object with
``decode_batch``, or an import path ``"package.module:attr"``. Each result says what the decoder was shown.

Bursts come from the open burst model (`hold.own_data`): give decay times and strengths directly, or the
bursts found in your own data by `hold.assess`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from breakwater_qec import decoders as plug
from breakwater_qec.hold.analysis import paired_ratio_interval
from breakwater_qec.hold.own_data import ReplayConfig, _Replay
from breakwater_qec.open_model.noise import add_noise


class _BpOsd:
    """BP+OSD (ldpc) on a detector error model: errors are the model's columns, priors its probabilities."""

    def __init__(self, dem, max_iter: int = 30, osd_order: int = 0):
        from ldpc import BpOsdDecoder  # noqa: PLC0415
        from scipy.sparse import csc_matrix  # noqa: PLC0415

        H, L, pri = dem_matrices(dem)
        self.L = L
        self.dec = BpOsdDecoder(
            csc_matrix(H),
            error_channel=list(pri),
            max_iter=max_iter,
            bp_method="minimum_sum",
            osd_method="osd_cs" if osd_order else "osd0",
            osd_order=osd_order,
        )

    def decode_batch(self, det):
        det = np.asarray(det, np.uint8)
        out = np.zeros((len(det), self.L.shape[0]), bool)
        for i, s in enumerate(det):
            e = self.dec.decode(s)
            out[i] = (self.L @ e) % 2 == 1
        return out


def dem_matrices(dem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check matrix H (detectors x errors), logical matrix L (observables x errors) and priors of a flattened
    detector error model, with identical columns merged (probabilities combined as independent flips)."""
    cols: dict[tuple, float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        dets, obs = [], []
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
        key = (
            tuple(sorted(set(d for d in dets if dets.count(d) % 2))),
            tuple(sorted(set(o for o in obs if obs.count(o) % 2))),
        )
        q = cols.get(key, 0.0)
        cols[key] = q * (1 - p) + p * (1 - q)
    keys = [k for k in cols if k[0] or k[1]]
    H = np.zeros((dem.num_detectors, len(keys)), np.uint8)
    L = np.zeros((dem.num_observables, len(keys)), np.uint8)
    for j, (dd, oo) in enumerate(keys):
        H[list(dd), j] = 1
        L[list(oo), j] = 1
    return H, L, np.asarray([cols[k] for k in keys])


def resolve(spec: Any, name: str | None = None) -> plug.Decoder:
    """A decoder plug-in from "D0", "F", "BPOSD", an import path "module:attr", a decoders.Decoder, or a
    Python object (sinter-style or factory; shown the background error model)."""
    if isinstance(spec, plug.Decoder):
        return spec
    if spec == "BPOSD":
        return plug.Decoder(
            "BPOSD", "quiet", lambda q, b, t: plug._Factory(_BpOsd, plug._dem(q)), {"builtin": "BPOSD"}
        )
    if isinstance(spec, str) and ":" in spec:
        return plug.resolve(name or spec, {"import": spec, "sees": "quiet"})
    if isinstance(spec, str):
        return plug.builtin(spec)
    return plug.from_object(spec, name or type(spec).__name__)


@dataclass
class DecoderComparison:
    distance: int
    hold: int
    shots: int
    bursts: list[dict]
    decoders: list[dict]  # name, sees, deployable
    failures: dict[str, dict[str, list[int]]]  # decoder -> schedule -> per-burst failures
    summary: dict = field(default_factory=dict)

    def report(self) -> str:
        lines = [
            f"Decoders under the hold: d = {self.distance}, hold {self.hold} rounds, {len(self.bursts)} bursts x "
            f"{self.shots} shots per basis and schedule (open burst model)",
            "| decoder | shown | standard failures | held failures | held / standard [95%] |",
            "|---|---|---|---|---|",
        ]
        for d in self.decoders:
            s = self.summary[d["name"]]
            lo, hi = s["held_over_standard_95pct"]
            lines.append(
                f"| {d['name']} | {d['sees']}{'' if d['deployable'] else ' (oracle)'} | {s['standard']} | "
                f"{s['held']} | {s['held_over_standard']:.3g} [{lo:.3g}, {hi:.3g}] |"
            )
        ref = self.decoders[0]["name"]
        for d in self.decoders[1:]:
            s = self.summary[d["name"]]
            lines.append(
                f"{d['name']} / {ref}: standard {s['vs_first_standard']:.3g}, held {s['vs_first_held']:.3g}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "distance": self.distance,
            "hold": self.hold,
            "shots_per_basis": self.shots,
            "bursts": self.bursts,
            "decoders": self.decoders,
            "failures": self.failures,
            "summary": self.summary,
        }


def compare(
    decoders: list,
    bursts: list[tuple[float, float]] | None = None,
    peak_excess: list[tuple[float, float]] | None = None,
    config: ReplayConfig | None = None,
    reps: int = 20000,
    progress=None,
) -> DecoderComparison:
    """Every decoder on the same burst shots, standard and held schedules.

    decoders: specs for `resolve` (the first is the reference for the ratios between decoders).
    bursts: (tau_rounds, scale) pairs in the open model's units; or peak_excess: (tau_rounds, excess
    detection probability per detector at the peak) pairs, as `hold.assess` measures them, converted to
    scales by matching. config: distance, hold, background, shots, footprint, dephasing."""
    cfg = config or ReplayConfig()
    rp = _Replay(cfg)
    if bursts is None:
        if peak_excess is None:
            raise ValueError("give bursts or peak_excess")
        cache: dict[float, float] = {}
        bursts = []
        for tau, ex in peak_excess:
            k = round(ex, 3)
            if k not in cache:
                cache[k] = rp.match_strength(ex)
            bursts.append((tau, cache[k]))
    decs = [resolve(s) for s in decoders]
    names = [d.name for d in decs]
    if len(set(names)) != len(names):
        raise ValueError(f"decoder names must differ: {names}")
    fails: dict[str, dict[str, list[int]]] = {n: {"standard": [], "held": []} for n in names}
    built: dict = {}
    for i, (tau, scale) in enumerate(bursts):
        b = rp.burst(tau, scale)
        seed = int.from_bytes(hashlib.sha256(f"{cfg.seed}:dec:{i}".encode()).digest()[:4], "little")
        for arm, sched in (("normal", "standard"), ("held", "held")):
            tot = dict.fromkeys(names, 0)
            for k, basis in enumerate(("Z", "X")):
                co = rp.compiled[(arm, basis)]
                quiet = add_noise(co, cfg.p)
                noisy = add_noise(co, cfg.p, b)
                det, obs = noisy.compile_detector_sampler(seed=seed + k).sample(
                    cfg.shots, separate_observables=True
                )
                for d in decs:
                    if d.sees == "burst":
                        dec = d.build(quiet, noisy, None)
                    else:
                        key = (d.name, arm, basis)
                        if key not in built:
                            built[key] = d.build(quiet, noisy, None)
                        dec = built[key]
                    pred = np.asarray(dec.decode(det), bool).reshape(len(det), -1)
                    tot[d.name] += int((pred != obs).any(axis=1).sum())
            for n in names:
                fails[n][sched].append(tot[n])
        if progress:
            progress(i + 1, len(bursts))
    draws = np.random.default_rng(0).integers(0, len(bursts), size=(reps, len(bursts)))
    summary = {}
    first = names[0]
    for n in names:
        st, he = (np.asarray(fails[n][k], float) for k in ("standard", "held"))
        summary[n] = {
            "standard": int(st.sum()),
            "held": int(he.sum()),
            "held_over_standard": float(he.sum() / st.sum()) if st.sum() else float("nan"),
            "held_over_standard_95pct": paired_ratio_interval(st, he, draws)
            if st.sum()
            else [float("nan")] * 2,
            "vs_first_standard": float(st.sum() / max(sum(fails[first]["standard"]), 1)),
            "vs_first_held": float(he.sum() / max(sum(fails[first]["held"]), 1)),
        }
    return DecoderComparison(
        cfg.distance,
        cfg.hold,
        cfg.shots,
        [{"tau_rounds": float(t), "scale": float(s)} for t, s in bursts],
        [{"name": d.name, "sees": d.sees, "deployable": d.deployable} for d in decs],
        fails,
        summary,
    )
