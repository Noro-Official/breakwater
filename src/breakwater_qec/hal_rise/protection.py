"""Greedy allocation of burst protection on a placed code.

Protected qubits are not affected by bursts (PACER's protection: a larger superconducting gap). Given a
budget, `greedy_protection` repeatedly protects the data qubit that most reduces the uncorrectable area,
breaking ties by the data-hit area and then by label. Greedy is a baseline, not an optimum; it is exact
for the stated burst model at every step.

The census is computed once. Protecting a qubit changes only the footprints that contain it, so each
candidate is scored by re-testing just those footprints, with erasure results cached by erased set.
`greedy_protection_reference` is the direct (slow) version, kept to check the fast one.
"""

from __future__ import annotations

import numpy as np

from .exposure import BurstModel, census, erasure_logicals
from .layout import PlacedCode


def _score(code, model, protected):
    fps = census(code, model, protected)
    a = model.step**2
    return (sum(f.count for f in fps if f.k > 0) * a, sum(len(f.data) * f.count for f in fps) * a)


def greedy_protection_reference(
    code: PlacedCode, model: BurstModel, budget: int, candidates: list[str] | None = None
) -> list[tuple[str, float]]:
    """Recomputes the whole census for every candidate. Slow; used to test `greedy_protection`."""
    cand = list(candidates or [f"d{i}" for i in range(code.n)])
    chosen: set = set()
    out = []
    for _ in range(min(budget, len(cand))):
        best = min(
            (c for c in cand if c not in chosen),
            key=lambda c: (_score(code, model, frozenset(chosen | {c})), c),
        )
        chosen.add(best)
        out.append((best, _score(code, model, frozenset(chosen))[0]))
    return out


def greedy_protection(
    code: PlacedCode, model: BurstModel, budget: int, candidates: list[str] | None = None
) -> list[tuple[str, float]]:
    """[(label, uncorrectable area after protecting it)] in the order chosen. Data-qubit candidates only."""
    cand = [c for c in (candidates or [f"d{i}" for i in range(code.n)])]
    if any(not c.startswith("d") for c in cand):
        raise ValueError("only data qubits change the erasure test; check-qubit protection is not scored")
    a = model.step**2
    fps = [(frozenset(f.data), f.count) for f in census(code, model)]
    cache: dict[frozenset, bool] = {}

    def bad(s: frozenset) -> bool:
        if s not in cache:
            kx, kz = erasure_logicals(code, np.array(sorted(s), int))
            cache[s] = (kx + kz) > 0
        return cache[s]

    by_qubit: dict[int, list[int]] = {}
    for i, (s, _cnt) in enumerate(fps):
        for q in s:
            by_qubit.setdefault(q, []).append(i)
    protected: set[int] = set()
    current = [s for s, _ in fps]
    status = [bad(s) for s in current]
    unc = sum(cnt for (_, cnt), b in zip(fps, status) if b)
    hit = sum(len(s) * cnt for s, (_, cnt) in zip(current, fps))
    out = []
    pool = sorted(int(c[1:]) for c in cand)
    for _ in range(min(budget, len(pool))):
        best = None
        for q in pool:
            if q in protected:
                continue
            d_unc = d_hit = 0
            for i in by_qubit.get(q, []):
                cnt = fps[i][1]
                new = current[i] - {q}
                d_unc += (bad(new) - status[i]) * cnt
                d_hit -= cnt
            key = ((unc + d_unc) * a, (hit + d_hit) * a, f"d{q}")
            if best is None or key < best[0]:
                best = (key, q)
        assert best is not None
        q = best[1]
        protected.add(q)
        for i in by_qubit.get(q, []):
            current[i] = current[i] - {q}
            nb = bad(current[i])
            unc += (nb - status[i]) * fps[i][1]
            hit -= fps[i][1]
            status[i] = nb
        out.append((f"d{q}", unc * a))
    return out


def greedy_protection_multi(
    code: PlacedCode,
    models: list[BurstModel],
    budget: int,
    weights: list[float] | None = None,
    candidates: list[str] | None = None,
    already: frozenset = frozenset(),
) -> list[tuple[str, float]]:
    """Greedy protection for a spread of burst sizes: at each step, the data qubit whose protection most
    reduces the weighted mean uncorrectable area over `models` (ties broken by weighted mean hit area, then
    label). [(label, weighted mean uncorrectable area after protecting it)]. With one model it chooses as
    `greedy_protection` does. `already`: labels of qubits protected beforehand; the choice starts from them
    and never returns them."""
    if not models:
        raise ValueError("give at least one burst model")
    if any(m.protected_radius_mm > 0 for m in models):
        return _greedy_slow(code, models, budget, weights, candidates, already)
    w = np.asarray(weights if weights is not None else [1.0] * len(models), float)
    if len(w) != len(models) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per model, not all zero")
    w = w / w.sum()
    cand = [c for c in (candidates or [f"d{i}" for i in range(code.n)])]
    if any(not c.startswith("d") for c in cand):
        raise ValueError("only data qubits change the erasure test; check-qubit protection is not scored")
    cache: dict[frozenset, bool] = {}

    def bad(s: frozenset) -> bool:
        if s not in cache:
            kx, kz = erasure_logicals(code, np.array(sorted(s), int))
            cache[s] = (kx + kz) > 0
        return cache[s]

    from typing import Any

    states: list[dict[str, Any]] = []
    for m in models:
        fps = [(frozenset(f.data), f.count) for f in census(code, m)]
        by_qubit: dict[int, list[int]] = {}
        for i, (s, _cnt) in enumerate(fps):
            for q in s:
                by_qubit.setdefault(q, []).append(i)
        current = [s for s, _ in fps]
        status = [bad(s) for s in current]
        states.append(
            {
                "a": m.step**2,
                "fps": fps,
                "by": by_qubit,
                "cur": current,
                "st": status,
                "unc": sum(cnt for (_, cnt), b in zip(fps, status) if b),
                "hit": sum(len(s) * cnt for s, (_, cnt) in zip(current, fps)),
            }
        )

    def apply(q: int) -> None:
        for st in states:
            for i in st["by"].get(q, []):
                st["cur"][i] = st["cur"][i] - {q}
                nb = bad(st["cur"][i])
                st["unc"] += (nb - st["st"][i]) * st["fps"][i][1]
                st["hit"] -= st["fps"][i][1]
                st["st"][i] = nb

    protected: set[int] = set()
    for lab in sorted(already):
        protected.add(int(lab[1:]))
        apply(int(lab[1:]))
    out = []
    pool = sorted(int(c[1:]) for c in cand if c not in already)
    for _ in range(min(budget, len(pool))):
        best = None
        for q in pool:
            if q in protected:
                continue
            u = h = 0.0
            for wi, st in zip(w, states):
                d_unc = d_hit = 0
                for i in st["by"].get(q, []):
                    cnt = st["fps"][i][1]
                    d_unc += (bad(st["cur"][i] - {q}) - st["st"][i]) * cnt
                    d_hit -= cnt
                u += wi * (st["unc"] + d_unc) * st["a"]
                h += wi * (st["hit"] + d_hit) * st["a"]
            key = (round(u, 12), round(h, 12), f"d{q}")
            if best is None or key < best[0]:
                best = (key, q)
        assert best is not None
        q = best[1]
        protected.add(q)
        apply(q)
        out.append((f"d{q}", float(sum(wi * st["unc"] * st["a"] for wi, st in zip(w, states)))))
    return out


def _greedy_slow(code, models, budget, weights, candidates, already) -> list[tuple[str, float]]:
    """Greedy protection when hardening is partial (a protected qubit can still be erased close to an
    impact): every candidate is scored by a fresh census, since protecting a qubit no longer just removes
    it from footprints."""
    from .exposure import exposure_profile

    w = np.asarray(weights if weights is not None else [1.0] * len(models), float)
    w = w / w.sum()
    chosen = set(already)
    pool = [c for c in (candidates or [f"d{i}" for i in range(code.n)]) if c not in chosen]
    out = []

    def score(prot):
        u = h = 0.0
        for wi, m in zip(w, models):
            p = exposure_profile(code, m, frozenset(prot))
            u += wi * p.uncorrectable_area_mm2
            h += wi * p.hit_area_mm2
        return u, h

    for _ in range(min(budget, len(pool))):
        best = min(
            (q for q in pool if q not in chosen),
            key=lambda q: (*(round(v, 12) for v in score(chosen | {q})), q),
        )
        chosen.add(best)
        out.append((best, float(score(chosen)[0])))
    return out
