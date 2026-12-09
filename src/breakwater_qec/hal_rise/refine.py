"""Exposure-aware placement refinement: a local search over a placed layout's qubit positions.

Selection (selection.py) picks the least-exposed layout HAL already produced. Refinement goes inside the
placement: it permutes qubits over the positions HAL chose, so the occupied grid sites, and hence the chip's
footprint, are unchanged. A move swaps the positions of two data qubits or of two check qubits. A move is kept
when it lowers the uncorrectable area at the design burst radius and keeps the total Tanner-edge length (the
coupler-length proxy HAL's own `avg_coupler_length` measures) within `max_wire_ratio` of the starting layout's,
and the longest edge within `max_edge_ratio`. Ties in area are broken by shorter wiring.

The search is first-improvement over random pairs, which is enough to answer the question it is for: how much
exposure is left on the table by placements that ignore it, at equal wiring cost. HAL's routing cost of the
refined placement is measured by re-routing it in HAL (research/experiments/hal_rise/export_layouts.py --refine).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .exposure import BurstModel, exposure_profile
from .layout import PlacedCode


def edges(code: PlacedCode) -> list[tuple[str, int, int]]:
    """Tanner edges as (check kind, check row, data column)."""
    out = []
    for kind, h in (("x", code.hx), ("z", code.hz)):
        for j, q in zip(*np.nonzero(h)):
            out.append((kind, int(j), int(q)))
    return out


def wiring(code: PlacedCode) -> tuple[float, float]:
    """(total, longest) Euclidean Tanner-edge length, in the layout's units."""
    L = []
    for kind, j, q in edges(code):
        c = (code.xcheck_xy if kind == "x" else code.zcheck_xy)[j]
        L.append(float(np.hypot(*(c - code.data_xy[q]))))
    return float(sum(L)), float(max(L))


def _swap(code: PlacedCode, group: str, a: int, b: int) -> PlacedCode:
    if group == "data":
        xy = code.data_xy.copy()
        xy[[a, b]] = xy[[b, a]]
        return replace(code, data_xy=xy)
    chk = np.vstack([code.xcheck_xy, code.zcheck_xy])
    chk[[a, b]] = chk[[b, a]]
    mx = len(code.xcheck_xy)
    return replace(code, xcheck_xy=chk[:mx], zcheck_xy=chk[mx:])


class DataPermutationExposure:
    """Uncorrectable area under permutations of the data qubits over fixed sites, updated incrementally.

    Keeps the hit matrix (impact point x data qubit at its current site). Swapping two data qubits' sites
    swaps two columns, which changes only the impact points that hit exactly one of the two; only those are
    re-tested, and erasure tests are cached by erased set. Check-qubit swaps cannot change the area (the
    correctability test uses data erasures only), so they need no evaluation. Matches `exposure_profile`'s
    uncorrectable area exactly (tested); the impact grid and the mm scaling depend only on the set of
    occupied sites, which a permutation leaves unchanged.
    """

    def __init__(self, code: PlacedCode, model: BurstModel):
        from .exposure import erasure_logicals, impact_centres

        self.code, self._erasure = code, erasure_logicals
        d, _, _ = code.positions_mm(model.pitch_mm, model.rule, model.cell_mm)
        c = impact_centres(code, model)
        self.H = ((c[:, None, :] - d[None, :, :]) ** 2).sum(-1) <= model.radius_mm**2
        self.cell = model.step**2
        self._cache: dict[bytes, bool] = {}
        self.bad = np.array([self._uncorrectable(row) for row in self.H], bool)

    def _uncorrectable(self, row: np.ndarray) -> bool:
        key = np.packbits(row).tobytes()
        v = self._cache.get(key)
        if v is None:
            kx, kz = self._erasure(self.code, np.nonzero(row)[0])
            v = self._cache[key] = (kx + kz) > 0
        return v

    @property
    def area(self) -> float:
        return float(self.bad.sum()) * self.cell

    def try_swap(self, a: int, b: int) -> tuple[float, np.ndarray, np.ndarray]:
        """(area after swapping data qubits a and b, affected rows, their new flags), without committing."""
        rows = np.nonzero(self.H[:, a] != self.H[:, b])[0]
        new = np.empty(len(rows), bool)
        for i, r in enumerate(rows):
            h = self.H[r].copy()
            h[a], h[b] = h[b], h[a]
            new[i] = self._uncorrectable(h)
        return self.area + (int(new.sum()) - int(self.bad[rows].sum())) * self.cell, rows, new

    def commit(self, a: int, b: int, rows: np.ndarray, new: np.ndarray) -> None:
        self.H[:, [a, b]] = self.H[:, [b, a]]
        self.bad[rows] = new


def refine(
    code: PlacedCode,
    model: BurstModel,
    iters: int = 400,
    seed: int = 0,
    max_wire_ratio: float = 1.0,
    max_edge_ratio: float = 1.25,
    patience: int = 150,
    max_seconds: float | None = None,
) -> tuple[PlacedCode, dict]:
    """Same search and the same choices as `refine_reference`, with incremental area evaluation."""
    import time

    t_end = None if max_seconds is None else time.monotonic() + max_seconds
    rng = np.random.default_rng(seed)
    w0, e0 = wiring(code)
    ev = DataPermutationExposure(code, model)
    a0 = area = ev.area
    best, wire = code, w0
    nd, nc = code.n, len(code.xcheck_xy) + len(code.zcheck_xy)
    tried = accepted = since = 0
    for _ in range(iters):
        group = "data" if rng.random() < nd / (nd + nc) else "check"
        m = nd if group == "data" else nc
        a, b = (int(v) for v in rng.choice(m, 2, replace=False))
        cand = _swap(best, group, a, b)
        w, e = wiring(cand)
        tried += 1
        if w > max_wire_ratio * w0 + 1e-9 or e > max_edge_ratio * e0 + 1e-9:
            since += 1
        else:
            if group == "data":
                ar, rows, new = ev.try_swap(a, b)
            else:
                ar, rows, new = area, None, None
            if ar < area - 1e-9 or (abs(ar - area) <= 1e-9 and w < wire - 1e-9):
                if rows is not None and new is not None:
                    ev.commit(a, b, rows, new)
                best, area, wire = cand, ar, w
                accepted += 1
                since = 0
            else:
                since += 1
        if since >= patience or (t_end is not None and time.monotonic() > t_end):
            break
    best = replace(
        best,
        name=code.name + "_refined",
        hardware={},
        provenance={
            **code.provenance,
            "refined_from": code.name,
            "refine": {
                "radius_mm": model.radius_mm,
                "iters": iters,
                "seed": seed,
                "max_wire_ratio": max_wire_ratio,
                "max_edge_ratio": max_edge_ratio,
                "max_seconds": max_seconds,
            },
        },
    )
    log = {
        "layout": code.name,
        "area_before": a0,
        "area_after": area,
        "wire_before": w0,
        "wire_after": wire,
        "longest_before": e0,
        "longest_after": wiring(best)[1],
        "moves_tried": tried,
        "moves_kept": accepted,
    }
    return best, log


def refine_reference(
    code: PlacedCode,
    model: BurstModel,
    iters: int = 400,
    seed: int = 0,
    max_wire_ratio: float = 1.0,
    max_edge_ratio: float = 1.25,
    patience: int = 150,
    max_seconds: float | None = None,
) -> tuple[PlacedCode, dict]:
    import time

    t_end = None if max_seconds is None else time.monotonic() + max_seconds
    rng = np.random.default_rng(seed)
    w0, e0 = wiring(code)
    a0 = exposure_profile(code, model).uncorrectable_area_mm2
    best, area, wire = code, a0, w0
    nd, nc = code.n, len(code.xcheck_xy) + len(code.zcheck_xy)
    tried = accepted = since = 0
    for _ in range(iters):
        group = "data" if rng.random() < nd / (nd + nc) else "check"
        m = nd if group == "data" else nc
        a, b = (int(v) for v in rng.choice(m, 2, replace=False))
        cand = _swap(best, group, a, b)
        w, e = wiring(cand)
        tried += 1
        if w > max_wire_ratio * w0 + 1e-9 or e > max_edge_ratio * e0 + 1e-9:
            since += 1
            continue
        ar = exposure_profile(cand, model).uncorrectable_area_mm2
        if ar < area - 1e-9 or (abs(ar - area) <= 1e-9 and w < wire - 1e-9):
            best, area, wire = cand, ar, w
            accepted += 1
            since = 0
        else:
            since += 1
        if since >= patience or (t_end is not None and time.monotonic() > t_end):
            break
    best = replace(
        best,
        name=code.name + "_refined",
        hardware={},
        provenance={
            **code.provenance,
            "refined_from": code.name,
            "refine": {
                "radius_mm": model.radius_mm,
                "iters": iters,
                "seed": seed,
                "max_wire_ratio": max_wire_ratio,
                "max_edge_ratio": max_edge_ratio,
                "max_seconds": max_seconds,
            },
        },
    )
    log = {
        "layout": code.name,
        "area_before": a0,
        "area_after": area,
        "wire_before": w0,
        "wire_after": wire,
        "longest_before": e0,
        "longest_after": wiring(best)[1],
        "moves_tried": tried,
        "moves_kept": accepted,
    }
    return best, log


def refine_all(
    codes: list[PlacedCode],
    radius_pitches: float = 4.0,
    pitch_mm: float = 1.15,
    iters: int = 1000,
    seed: int = 0,
) -> tuple[list[PlacedCode], list[dict]]:
    """Refine every layout at one design radius; also report the refined layouts' area at the other radii."""
    from .sweep import RADII_PITCHES

    model = BurstModel(radius_pitches * pitch_mm, pitch_mm)
    out, logs = [], []
    for c in codes:
        r, log = refine(c, model, iters=iters, seed=seed)
        log.update(
            code=c.provenance.get("code"),
            hal_layout=c.provenance.get("hal_layout"),
            seed=c.provenance.get("seed"),
            hardware_complexity=c.hardware.get("hardware_complexity"),
            design_radius_pitches=radius_pitches,
            other_radii={
                str(rp): {
                    "before": exposure_profile(c, BurstModel(rp * pitch_mm, pitch_mm)).uncorrectable_area_mm2,
                    "after": exposure_profile(r, BurstModel(rp * pitch_mm, pitch_mm)).uncorrectable_area_mm2,
                }
                for rp in RADII_PITCHES
                if rp != radius_pitches
            },
        )
        out.append(r)
        logs.append(log)
    return out, logs
