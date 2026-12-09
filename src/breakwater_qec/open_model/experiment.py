"""Burst experiments on the open model: layouts, events, decoding, and per-event task tables.

Layouts protect ancillas against bursts (data qubits are always protected, as in PACER, where data keep the
strong gap). With a budget of B protected ancillas:

* typed: the measured-type ancillas within typed depth w of each merge's seam (`operations.typed_band`);
  B is the size of this band;
* shallow: the B protectable ancillas nearest any merge's seam, of either type;
* none: no ancilla protected; universal: every ancilla protected.

Decoders: D0 matches with the background-only error model; F with the error model of the circuit that
includes the realised burst (the oracle, as PACER's F). Each event's arms share its impact, onset and
shot seed. Output rows follow Breakwater's block format, so `m3_analysis.load_table` and the paired
statistics read them unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, replace

import numpy as np

from .. import operations as ops
from .compile import compile_operation
from .noise import Burst, add_noise


def layouts(op: ops.Operation, w: int) -> dict[str, frozenset]:
    band = ops.typed_band(op, w)
    seam = [op.coordinates[q] for q in op.merge_only]
    prot = op.protectable

    def dist(q):
        x, y = op.coordinates[q]
        return min(math.hypot(x - a, y - b) for a, b in seam)

    shallow = sorted(prot, key=lambda q: (dist(q), q))[: len(band)]
    return {
        "typed": frozenset(band),
        "shallow": frozenset(shallow),
        "none": frozenset(),
        "universal": frozenset(prot),
    }


def impact_box(op: ops.Operation, pitch_mm: float, margin_mm: float) -> tuple[np.ndarray, np.ndarray]:
    xy = np.array([op.coordinates[q] for q in op.sites], float) * pitch_mm / 2.0
    return xy.min(0) - margin_mm, xy.max(0) + margin_mm


def events(op: ops.Operation, n: int, seed: int, pitch_mm: float = 1.15, margin_mm: float = 1.15) -> dict:
    rng = np.random.default_rng(seed)
    lo, hi = impact_box(op, pitch_mm, margin_mm)
    last = max(m.rounds[1] for m in op.merges)
    return {
        "xy": rng.uniform(lo, hi, size=(n, 2)),
        "onset": rng.integers(0, last, size=n),
        "stratum": np.zeros(n, int),
        "pool_counts": np.array([n]),
    }


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps([str(p) for p in parts]).encode()).digest()[:4], "little")


class Experiment:
    def __init__(
        self,
        op: ops.Operation,
        burst: Burst,
        p: float = 1e-3,
        w: int = 5,
        shots: int = 2048,
        prep: dict | None = None,
        measure: dict | None = None,
        seed: int = 0,
        decoders: tuple[str, ...] = ("D0", "F"),
    ):
        self.op, self.burst, self.p, self.shots, self.seed = op, burst, p, shots, seed
        self.decoders = tuple(decoders)
        self._est: dict = {}
        self.layouts = layouts(op, w)
        self.data_sites = frozenset(q for q in op.sites if op.role[q] == "data")
        self.compiled = {b: compile_operation(op, b, prep=prep, measure=measure) for b in ("Z", "X")}
        self._d0: dict = {}

    def d0(self, basis: str):
        import pymatching  # noqa: PLC0415

        if basis not in self._d0:
            c = add_noise(self.compiled[basis], self.p)
            self._d0[basis] = pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
            )
        return self._d0[basis]

    def estimator(self, arm: str, basis: str):
        """The deployable estimated-event decoder E for this layout and basis (built once, then cached)."""
        from .decoders import EstimatedEventDecoder

        if (arm, basis) not in self._est:
            self._est[(arm, basis)] = EstimatedEventDecoder(self, arm, basis)
        return self._est[(arm, basis)]

    def task(self, e: int, xy, onset: int, arm: str, basis: str) -> dict:
        import pymatching  # noqa: PLC0415

        t0 = time.perf_counter()
        co = self.compiled[basis]
        b = replace(
            self.burst,
            x_mm=float(xy[0]),
            y_mm=float(xy[1]),
            onset=int(onset),
            protected=self.layouts[arm],
            data_sites=self.data_sites,
        )
        c = add_noise(co, self.p, b)
        det, obs = c.compile_detector_sampler(seed=_seed(self.seed, e, basis)).sample(
            self.shots, separate_observables=True
        )
        f_match = pymatching.Matching.from_detector_error_model(
            c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        )
        hist, wrong = {}, {}
        decs = [("D0", self.d0(basis)), ("F", f_match)]
        if "E" in self.decoders:
            decs.append(("E", self.estimator(arm, basis)))
        for name, m in decs:
            pred = m.decode_batch(det)
            w = (pred != obs).any(1)
            hist[name] = np.bincount(w.astype(int), minlength=4).astype(int).tolist()
            wrong[name] = w

        def jt(a, b):
            return (
                np.bincount(wrong[a].astype(int) + 2 * wrong[b].astype(int), minlength=4).astype(int).tolist()
            )

        joint = {"D0|F": jt("D0", "F")}
        if "E" in wrong:
            joint.update({"D0|E": jt("D0", "E"), "E|F": jt("E", "F")})
        return {
            "arm": arm,
            "e": int(e),
            "mode": basis,
            "shots": self.shots,
            "onset": int(onset),
            "hist": hist,
            "joint": joint,
            "sec": time.perf_counter() - t0,
        }

    def quiet(self, basis: str, shots: int) -> dict:
        c = add_noise(self.compiled[basis], self.p)
        det, obs = c.compile_detector_sampler(seed=_seed(self.seed, "quiet", basis)).sample(
            shots, separate_observables=True
        )
        out: dict = {
            "fails": int((self.d0(basis).decode_batch(det) != obs).any(1).sum()),
            "shots": int(shots),
        }
        if "E" in self.decoders:  # E's quiet rate depends on the layout its candidates are built for
            out["E"] = {
                arm: int((self.estimator(arm, basis).decode_batch(det) != obs).any(1).sum())
                for arm in self.layouts
            }
        return out

    def describe(self) -> dict:
        return {
            "operation": self.op.name,
            "distance": self.op.distance,
            "p": self.p,
            "shots": self.shots,
            "burst": {k: v for k, v in asdict(self.burst).items() if k not in ("protected", "data_sites")},
            "layouts": {k: len(v) for k, v in self.layouts.items()},
            "compiled": {b: self.compiled[b].report for b in ("Z", "X")},
        }
