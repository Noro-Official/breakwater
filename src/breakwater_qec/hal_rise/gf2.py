"""Rank over GF(2) by Gaussian elimination on packed rows."""

from __future__ import annotations

import numpy as np


def rank(m: np.ndarray) -> int:
    m = np.asarray(m, np.uint8) % 2
    if m.size == 0:
        return 0
    rows = [int("".join(map(str, r)), 2) for r in m if r.any()]
    r = 0
    basis: list[int] = []
    for v in rows:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
            basis.sort(reverse=True)
            r += 1
    return r


def row_reduce(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2) and its pivot columns."""
    a = np.asarray(m, np.uint8).copy() % 2
    rows, cols = a.shape
    piv: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(a[r:, c])[0]
        if not len(nz):
            continue
        p = r + nz[0]
        a[[r, p]] = a[[p, r]]
        for i in np.nonzero(a[:, c])[0]:
            if i != r:
                a[i] ^= a[r]
        piv.append(c)
        r += 1
    return a[:r], piv


def nullspace(m: np.ndarray) -> np.ndarray:
    """A basis of {v : m v = 0} over GF(2), one vector per row."""
    m = np.asarray(m, np.uint8) % 2
    n = m.shape[1]
    rref, piv = row_reduce(m) if m.size else (np.zeros((0, n), np.uint8), [])
    free = [c for c in range(n) if c not in piv]
    out = np.zeros((len(free), n), np.uint8)
    for i, f in enumerate(free):
        out[i, f] = 1
        for r, p in enumerate(piv):
            out[i, p] = rref[r, f]
    return out


def logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent logical operators of the CSS code (Hx, Hz), returned as (X logicals, Z logicals), each
    k x n: an X logical commutes with every Z check and is not a product of X checks; a Z logical likewise
    with the roles swapped."""

    def pick(commute_with: np.ndarray, modulo: np.ndarray) -> np.ndarray:
        chosen: list[np.ndarray] = []
        base = rank(modulo)
        for v in nullspace(commute_with):
            if rank(np.vstack([modulo, *chosen, v])) > base + len(chosen):
                chosen.append(v)
        return np.array(chosen, np.uint8).reshape(-1, commute_with.shape[1])

    return pick(hz, hx), pick(hx, hz)
