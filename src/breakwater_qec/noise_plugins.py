"""Noise plug-ins: physics besides bursts, added to a circuit for burst_failure, compare_decoders and
stress_test.

A plug-in is anything with `apply(circuit) -> circuit`. Three built-ins, each described in experiment files
as {"kind": ..., ...}:

    {"kind": "leakage", "qubit": "centre" | index, "onset": 0, "rounds": 40, "p": 0.75}
        one qubit depolarised with probability p every round for `rounds` rounds from `onset`: the local
        excursion a leaked or TLS-coupled qubit causes (2 or 3 detectors lit for tens of rounds). Stim has no
        leakage state, so this is its effect on detectors, not the leakage itself.
    {"kind": "drift", "slope_per_round": 0.01}
        every noise channel already in the circuit scaled by (1 + slope * round), capped at its valid range:
        calibration drifting during a run.
    {"kind": "crosstalk", "p": 1e-3, "distance": 1.0}
        DEPOLARIZE2(p) on every pair of qubits within `distance` nearest-neighbour spacings, every round:
        correlated two-qubit errors between neighbours.

Rounds are counted as add_burst counts them (stim_burst.round_plan), so plug-ins and bursts line up. Decoders
in Breakwater keep the error model they were built for; a plug-in is physics they were not told about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NOISE = {"DEPOLARIZE1": 0.75, "DEPOLARIZE2": 15 / 16, "X_ERROR": 0.5, "Y_ERROR": 0.5, "Z_ERROR": 0.5}


def _coords(circuit) -> dict[int, tuple[float, float]]:
    out = {}
    for q, c in circuit.get_final_qubit_coordinates().items():
        out[q] = (float(c[0]), float(c[1]) if len(c) > 1 else 0.0)
    if not out:
        raise ValueError("noise plug-ins need QUBIT_COORDS")
    return out


def _need_rounds(mode: str, what: str) -> None:
    if mode == "none":
        raise ValueError(f"{what}: the circuit gives no way to count rounds (no detector time coordinates)")


@dataclass
class Leakage:
    qubit: Any = "centre"
    onset: int = 0
    rounds: int = 40
    p: float = 0.75

    def __post_init__(self):
        if not 0 <= self.p <= 0.75 or self.rounds < 1:
            raise ValueError("leakage: p in [0, 0.75], rounds >= 1")

    def target(self, circuit) -> int:
        xy = _coords(circuit)
        if self.qubit == "centre":
            cx = np.mean([v[0] for v in xy.values()])
            cy = np.mean([v[1] for v in xy.values()])
            return min(xy, key=lambda q: (xy[q][0] - cx) ** 2 + (xy[q][1] - cy) ** 2)
        q = int(self.qubit)
        if q not in xy:
            raise ValueError(f"leakage: qubit {q} has no coordinates in the circuit")
        return q

    def apply(self, circuit):
        import stim

        from .stim_burst import round_plan

        q = self.target(circuit)
        mode, flat, starts, _ = round_plan(circuit)
        _need_rounds(mode, "leakage")
        out = stim.Circuit()
        for i, inst in enumerate(flat):
            r = starts.get(i)
            if r is not None and self.onset <= r < self.onset + self.rounds:
                out.append("DEPOLARIZE1", [q], self.p)
            out.append(inst)
        return out


@dataclass
class Drift:
    slope_per_round: float = 0.01

    def apply(self, circuit):
        import stim

        from .stim_burst import round_plan

        mode, flat, _, current = round_plan(circuit)
        _need_rounds(mode, "drift")
        out = stim.Circuit()
        for i, inst in enumerate(flat):
            cap = NOISE.get(inst.name)
            if cap is not None:
                f = max(0.0, 1 + self.slope_per_round * current[i])
                args = [min(cap, a * f) for a in inst.gate_args_copy()]
                out.append(stim.CircuitInstruction(inst.name, inst.targets_copy(), args, tag=inst.tag))
            else:
                out.append(inst)
        return out


@dataclass
class Crosstalk:
    p: float = 1e-3
    distance: float = 1.0

    def __post_init__(self):
        if not 0 <= self.p <= 15 / 16 or self.distance <= 0:
            raise ValueError("crosstalk: p in [0, 15/16], distance > 0")

    def pairs(self, circuit) -> list[tuple[int, int]]:
        xy = _coords(circuit)
        qs = sorted(xy)
        pts = np.array([xy[q] for q in qs])
        d = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
        np.fill_diagonal(d, np.inf)
        nn = float(np.median(d.min(1)))
        return [
            (qs[a], qs[b])
            for a in range(len(qs))
            for b in range(a + 1, len(qs))
            if d[a, b] <= self.distance * nn * (1 + 1e-9)
        ]

    def apply(self, circuit):
        import stim

        from .stim_burst import round_plan

        pairs = self.pairs(circuit)
        mode, flat, starts, _ = round_plan(circuit)
        _need_rounds(mode, "crosstalk")
        out = stim.Circuit()
        for i, inst in enumerate(flat):
            if i in starts and self.p > 0:
                for a, b in pairs:
                    out.append("DEPOLARIZE2", [a, b], self.p)
            out.append(inst)
        return out


KINDS = {"leakage": Leakage, "drift": Drift, "crosstalk": Crosstalk}


def resolve(spec) -> Any:
    """A plug-in from {"kind": ..., ...} or an object with apply(circuit)."""
    if hasattr(spec, "apply"):
        return spec
    if not isinstance(spec, dict) or spec.get("kind") not in KINDS:
        raise ValueError(
            f"noise plug-in: give {{'kind': one of {sorted(KINDS)}, ...}} or an object with apply()"
        )
    args = {k: v for k, v in spec.items() if k != "kind"}
    from dataclasses import fields

    cls: Any = KINDS[spec["kind"]]
    allowed = {f.name for f in fields(cls)}
    bad = set(args) - allowed
    if bad:
        raise ValueError(
            f"noise plug-in {spec['kind']}: unknown settings {sorted(bad)}; it takes {sorted(allowed)}"
        )
    return cls(**args)


def apply_all(circuit, plugins: list | None):
    for p in plugins or []:
        circuit = resolve(p).apply(circuit)
    return circuit


def describe(spec) -> dict:
    if isinstance(spec, dict):
        return dict(spec)
    return {"python_object": repr(spec)}
