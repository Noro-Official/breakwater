"""A bivariate bicycle (qLDPC) memory circuit with qubit coordinates, for testing decoders on hyperedges.

The [[72, 12, 6]] code of Bravyi et al., Nature 627, 778 (2024): l = m = 6, A = x^3 + y + y^2,
B = y^3 + x + x^2. The syndrome circuit here measures X checks, then Z checks, with one CNOT layer per
polynomial term. It is simpler and deeper than the paper's interleaved schedule, so its logical error rates
are not the paper's. Data qubits sit at integer sites (left block) and half-integer sites (right block) of
an unrolled torus; checks sit in between.
"""

from __future__ import annotations

import numpy as np
import stim

A = [(3, 0), (0, 1), (0, 2)]
B = [(0, 3), (1, 0), (2, 0)]


def _nullspace(M: np.ndarray) -> np.ndarray:
    M = M.copy() % 2
    pivots, r = [], 0
    for c in range(M.shape[1]):
        hit = np.nonzero(M[r:, c])[0]
        if not len(hit):
            continue
        M[[r, r + hit[0]]] = M[[r + hit[0], r]]
        rows = np.nonzero(M[:, c])[0]
        M[rows[rows != r]] ^= M[r]
        pivots.append(c)
        r += 1
        if r == len(M):
            break
    free = [c for c in range(M.shape[1]) if c not in pivots]
    out = np.zeros((len(free), M.shape[1]), np.uint8)
    for i, f in enumerate(free):
        out[i, f] = 1
        out[i, pivots] = M[: len(pivots), f]
    return out


def _logicals(kernel: np.ndarray, stabilizers: np.ndarray) -> np.ndarray:
    """Rows of `kernel` independent of `stabilizers` and of each other."""
    basis: dict[int, np.ndarray] = {}

    def add(v):
        v = v.copy()
        while v.any():
            p = int(np.argmax(v))
            if p not in basis:
                basis[p] = v
                return True
            v ^= basis[p]
        return False

    for s in stabilizers:
        add(s)
    return np.array([v for v in kernel if add(v)], np.uint8)


def memory_z(rounds: int, p: float, ell: int = 6, m: int = 6) -> stim.Circuit:
    """Z-basis memory with depolarising noise p after gates and flips p on reset and measurement."""
    n = ell * m

    def site(i, j):
        return (i % ell) * m + j % m

    cells = [(i, j) for i in range(ell) for j in range(m)]
    # X check s touches left A s, right B s; Z check s touches left B^T s, right A^T s
    x_layers = [[site(i + a, j + b) for i, j in cells] for a, b in A] + [
        [n + site(i + a, j + b) for i, j in cells] for a, b in B
    ]
    z_layers = [[site(i - a, j - b) for i, j in cells] for a, b in B] + [
        [n + site(i - a, j - b) for i, j in cells] for a, b in A
    ]
    Hx, Hz = np.zeros((n, 2 * n), np.uint8), np.zeros((n, 2 * n), np.uint8)
    for H, layers in ((Hx, x_layers), (Hz, z_layers)):
        for layer in layers:
            H[np.arange(n), layer] ^= 1
    assert not ((Hx.astype(int) @ Hz.T) % 2).any()
    logical_z = _logicals(_nullspace(Hx), Hz)

    data, xa, za = range(2 * n), range(2 * n, 3 * n), range(3 * n, 4 * n)
    c = stim.Circuit()
    for k, (dx, dy) in enumerate(((0, 0), (0.5, 0.5), (0.5, 0), (0, 0.5))):
        for s, (i, j) in enumerate(cells):
            c.append("QUBIT_COORDS", [k * n + s], [i + dx, j + dy])
    c.append("R", data)
    c.append("X_ERROR", data, p)
    anc = [*xa, *za]

    def one_round(first: bool):
        r = stim.Circuit()
        r.append("R", anc)
        r.append("X_ERROR", anc, p)
        r.append("H", xa)
        r.append("DEPOLARIZE1", xa, p)
        for layers, a, control in ((x_layers, xa, True), (z_layers, za, False)):
            for layer in layers:
                t = [q for s, d in enumerate(layer) for q in ((a[s], d) if control else (d, a[s]))]
                r.append("TICK")
                r.append("CX", t)
                r.append("DEPOLARIZE2", t, p)
        r.append("H", xa)
        r.append("DEPOLARIZE1", xa, p)
        r.append("X_ERROR", anc, p)
        r.append("M", anc)
        for s, (i, j) in enumerate(cells):
            for k, dx, dy in ((0, 0.5, 0.0), (1, 0.0, 0.5)):
                if first and k == 0:
                    continue
                rec = [stim.target_rec(-2 * n + k * n + s)]
                if not first:
                    rec.append(stim.target_rec(-4 * n + k * n + s))
                r.append("DETECTOR", rec, [i + dx, j + dy, 0])
        r.append("SHIFT_COORDS", [], [0, 0, 1])
        r.append("TICK")
        return r

    c += one_round(True)
    if rounds > 1:
        c.append(stim.CircuitRepeatBlock(rounds - 1, one_round(False)))
    c.append("X_ERROR", data, p)
    c.append("M", data)
    for s, (i, j) in enumerate(cells):
        rec = [stim.target_rec(-2 * n + int(q)) for q in np.nonzero(Hz[s])[0]]
        c.append("DETECTOR", [*rec, stim.target_rec(-3 * n + s)], [i, j + 0.5, 0])
    for k, v in enumerate(logical_z):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-2 * n + int(q)) for q in np.nonzero(v)[0]], k)
    return c
