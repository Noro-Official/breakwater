"""The fast window-score backends against the reference arithmetic."""

import numpy as np
import pytest

from breakwater_qec import burst_window as bw
from breakwater_qec.burst_fit import BurstFinder, DetectorGrid, FitConfig


def _finder(cap, S=12, W=7, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.stack([np.arange(S) % 4, np.arange(S) // 4], 1).astype(float)
    g = DetectorGrid(xy=xy, index=np.arange(30 * S).reshape(30, S), types=np.array(["X"] * S))
    f = BurstFinder(g, FitConfig(window=W, neighbourhood=1.5, detector_cap=cap, calibration_shots=200))
    f.calibrate(rng.random((200, 30 * S)) < 0.1)
    return f, rng


def _chunk(rng, S, rows=4000):
    x = rng.random((rows, S)) < 0.1
    x[1500:1900, :5] |= rng.random((400, 5)) < 0.5  # a burst, so scores span a wide range
    return x


@pytest.mark.parametrize("cap", [None, 3.0])
def test_numpy_backend_is_bit_identical(cap, monkeypatch):
    f, rng = _finder(cap)
    x = _chunk(rng, f.g.xy.shape[0])
    monkeypatch.setenv("BREAKWATER_SCORE_BACKEND", "numpy")
    assert np.array_equal(f.window_scores(x), f._window_scores_reference(x))


@pytest.mark.parametrize("cap", [None, 3.0])
@pytest.mark.parametrize("name", ["numba", "torch"])
def test_compiled_backends_match(cap, name, monkeypatch):
    if name == "numba":
        pytest.importorskip("numba")
    elif bw._load_torch() is None:
        pytest.skip("torch with CUDA not available")
    f, rng = _finder(cap)
    x = _chunk(rng, f.g.xy.shape[0])
    monkeypatch.setenv("BREAKWATER_SCORE_BACKEND", name)
    got, ref = f.window_scores(x), f._window_scores_reference(x)
    assert got.dtype == np.float64 and got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12)
    if cap is None:  # plain sums of integer counts are exact in any order
        assert np.array_equal(got, ref)


def test_window_counts_exact():
    rng = np.random.default_rng(1)
    x = rng.random((1000, 9)) < 0.3
    c = np.concatenate([np.zeros((1, 9)), np.cumsum(x.astype(float), 0)])
    assert np.array_equal(bw.window_counts(x, 25), (c[25:] - c[:-25]).astype(np.int32))


def test_short_chunk_and_bad_backend(monkeypatch):
    f, rng = _finder(3.0)
    assert f.window_scores(np.zeros((3, f.g.xy.shape[0]), bool)).shape == (0,)
    monkeypatch.setenv("BREAKWATER_SCORE_BACKEND", "fortran")
    with pytest.raises(ValueError):
        f.window_scores(_chunk(rng, f.g.xy.shape[0]))
