"""Fast window scores for BurstFinder's "window" score.

The score of the window starting at round i is

    max over detectors s of (n_s - mean_s) / sd_s,   n_s = sum over neighbours j of s of v_j,

where v_j is detector j's detection count over rounds i .. i + W - 1 (plain score) or that count's own z,
capped at `cap` (footprint score). Counts are integers, so they are computed exactly in integer arithmetic.

Backends, chosen by the environment variable BREAKWATER_SCORE_BACKEND (default "auto"):

- "numpy": bit-identical to the reference arithmetic (float64 counts from cumulative sums, a float64
  matrix product with the neighbourhood matrix). It is faster than the reference because counts come from
  an integer cumulative sum along contiguous memory, and only the branch in use is computed.
- "numba": one compiled pass over the rows: sliding counts, a lookup table for the capped z of each
  possible count, and the neighbourhood sums. It adds the neighbours in index order, where the matrix
  product may group them differently, so scores can differ from "numpy" in the last bits (about 1e-15
  relative); thresholds and events are unaffected unless a score lies within that distance of the threshold.
- "torch": the same arithmetic on a CUDA GPU in float64 (summation order as cuBLAS chooses, so last-bit
  differences as for "numba").
- "auto": "numba" when it imports, otherwise "numpy".

Every backend returns float64 scores.
"""

from __future__ import annotations

import os

import numpy as np

_ENV = "BREAKWATER_SCORE_BACKEND"
_numba_kernel = None
_torch = None


def backend() -> str:
    b = os.environ.get(_ENV, "auto").strip().lower()
    if b not in ("auto", "numpy", "numba", "torch"):
        raise ValueError(f"{_ENV} must be auto, numpy, numba or torch, not {b!r}")
    if b == "auto":
        return "numba" if _load_numba() is not None else "numpy"
    if b == "numba" and _load_numba() is None:
        raise ImportError(f"{_ENV}=numba but numba is not installed")
    if b == "torch" and _load_torch() is None:
        raise ImportError(f"{_ENV}=torch but torch with CUDA is not available")
    return b


def window_counts(x: np.ndarray, W: int) -> np.ndarray:
    """Detections per detector in every W-round window: (rounds - W + 1) x S int32, exact. Summing along
    contiguous memory (the transposed array) is several times faster than numpy's cumsum down axis 0."""
    S = x.shape[1]
    xt = np.ascontiguousarray(x.T)
    c = np.zeros((S, xt.shape[1] + 1), np.int32)
    np.cumsum(xt, 1, dtype=np.int32, out=c[:, 1:])
    return np.ascontiguousarray((c[:, W:] - c[:, :-W]).T)


def scores(x: np.ndarray, W: int, N: np.ndarray, cap: float | None, d_mean, d_sd, n_mean, n_sd) -> np.ndarray:
    """Window scores of x (rounds x S, bool). cap None: plain score, n_mean/n_sd are the neighbourhood-sum
    statistics (w_mean, w_sd). cap a number: footprint score, d_mean/d_sd per detector and n_mean/n_sd
    (c_mean, c_sd) for the capped sum."""
    b = backend()
    if b == "numba":
        return _scores_numba(x, W, N, cap, d_mean, d_sd, n_mean, n_sd)
    if b == "torch":
        return _scores_torch(x, W, N, cap, d_mean, d_sd, n_mean, n_sd)
    return _scores_numpy(x, W, N, cap, d_mean, d_sd, n_mean, n_sd)


def _scores_numpy(x, W, N, cap, d_mean, d_sd, n_mean, n_sd):
    k = window_counts(x, W)
    if cap is None:
        return ((k.astype(float) @ N - n_mean) / n_sd).max(1)
    zd = np.minimum((k - d_mean) / d_sd, cap)  # int32 with float32 promotes to float64, as before
    return ((zd @ N - n_mean) / n_sd).max(1)


def _table(W: int, S: int, cap, d_mean, d_sd) -> np.ndarray:
    """(W + 1) x S: each detector's value for each possible window count, computed as the reference does."""
    k = np.arange(W + 1, dtype=np.int32)[:, None]
    if cap is None:
        return np.broadcast_to(k.astype(float), (W + 1, S)).copy()
    return np.ascontiguousarray(np.minimum((k - d_mean) / d_sd, cap))


def _neighbours(N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """CSR lists of each column's nonzero rows: n_s sums v_j over j with N[j, s] != 0 (N is 0/1)."""
    ptr, idx = [0], []
    for s in range(N.shape[1]):
        js = np.nonzero(N[:, s])[0]
        if not np.all(N[js, s] == 1.0):
            raise ValueError("neighbourhood matrix must be 0/1")
        idx.extend(js.tolist())
        ptr.append(len(idx))
    return np.array(ptr, np.int64), np.array(idx, np.int64)


def _load_numba():
    global _numba_kernel
    if _numba_kernel is not None:
        return _numba_kernel
    try:
        import numba
    except ImportError:
        return None

    @numba.njit(cache=True, nogil=True)
    def kernel(x, W, T, N, n_mean, n_sd):  # pragma: no cover - compiled
        # n_s = sum_j v_j N[j, s] with j ascending. N is 0/1, so each term is v_j or +0.0 and the sum equals
        # the neighbour-list sum in the same order; the dense inner loop over s vectorises.
        R, S = x.shape
        n = R - W + 1
        out = np.empty(n)
        k = np.zeros(S, np.int64)
        for r in range(W):
            for s in range(S):
                k[s] += x[r, s]
        acc = np.empty(S)
        for i in range(n):
            if i > 0:
                a, b = i + W - 1, i - 1
                for s in range(S):
                    k[s] += np.int64(x[a, s]) - np.int64(x[b, s])
            acc[:] = 0.0
            for j in range(S):
                vj = T[k[j], j]
                for s in range(S):
                    acc[s] += vj * N[j, s]
            best = -np.inf
            for s in range(S):
                z = (acc[s] - n_mean[s]) / n_sd[s]
                if z > best:
                    best = z
            out[i] = best
        return out

    _numba_kernel = kernel
    return kernel


def _scores_numba(x, W, N, cap, d_mean, d_sd, n_mean, n_sd):
    S = x.shape[1]
    _neighbours(N)  # checks N is 0/1
    T = _table(W, S, cap, d_mean, d_sd)
    xu = (
        x.view(np.uint8)
        if x.dtype == np.bool_ and x.flags.c_contiguous
        else np.ascontiguousarray(x, dtype=np.uint8)
    )
    return _load_numba()(
        xu,
        int(W),
        T,
        np.ascontiguousarray(N, np.float64),
        np.asarray(n_mean, np.float64),
        np.asarray(n_sd, np.float64),
    )


def _load_torch():
    global _torch
    if _torch is not None:
        return _torch
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    _torch = torch
    return torch


def _scores_torch(x, W, N, cap, d_mean, d_sd, n_mean, n_sd):
    torch = _load_torch()
    dev = torch.device("cuda")
    S = x.shape[1]
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.uint8)).to(dev)
    c = torch.zeros((xt.shape[0] + 1, S), dtype=torch.int32, device=dev)
    c[1:] = torch.cumsum(xt, 0, dtype=torch.int32)
    k = (c[W:] - c[:-W]).long()  # exact counts
    T = torch.from_numpy(_table(W, S, cap, d_mean, d_sd)).to(dev)  # float64
    v = torch.gather(T, 0, k)  # v[i, s] = T[k[i, s], s]
    Nt = torch.from_numpy(np.ascontiguousarray(N, dtype=np.float64)).to(dev)
    m = torch.from_numpy(np.asarray(n_mean, np.float64)).to(dev)
    sd = torch.from_numpy(np.asarray(n_sd, np.float64)).to(dev)
    out = ((v @ Nt - m) / sd).amax(1)
    return out.cpu().numpy()
