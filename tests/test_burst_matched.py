"""The matched-filter score finds weak long bursts that the window score misses (synthetic chain, no Stim)."""

import numpy as np
import pytest
from test_burst_footprint import R, S, _grid

from breakwater_qec.burst_fit import BurstFinder, FitConfig, StreamingBurstDetector, _forward, data_threshold


def _stream(shots, bursts, amp, tau=150, p=0.03, seed=0):
    rng = np.random.default_rng(seed)
    T = shots * R
    prob = np.full((T, S), p)
    t = np.arange(int(5 * tau))[:, None]
    for t0, c in bursts:
        r = np.abs(np.arange(S) - c)[None, :]
        seg = prob[t0 : t0 + len(t)]
        seg += amp * np.exp(-t[: len(seg)] / tau) * np.exp(-r / 4)
    return (rng.random((T, S)) < np.minimum(prob, 0.5)).reshape(shots, R * S)


def _recovered(cfg, det, quiet, onsets):
    chunks = (quiet[a : a + 500] for a in range(0, len(quiet), 500))
    cfg.z_threshold = data_threshold(
        _grid(), chunks, target_rounds=quiet.shape[0] * R, false_alarms=0.05, cfg=cfg
    )["threshold"]
    f = BurstFinder(_grid(), cfg)
    for a in range(0, len(det), 500):
        f.feed(det[a : a + 500])
    ev = f.finish()
    lead = f.W * f.P
    hit = sum(any(o - lead <= e.start <= o + 300 for e in ev) for o in onsets)
    other = sum(not any(o - lead <= e.start <= o + 300 for o in onsets) for e in ev)
    return hit, other


def test_forward_kernel_matches_direct_sum():
    x = np.random.default_rng(0).random((200, 3))
    ref = np.array(
        [[sum(np.exp(-k / 7.0) * x[i + k, j] for k in range(20)) for j in range(3)] for i in range(181)]
    )
    assert np.abs(_forward(x, 7.0, 20) - ref).max() < 1e-12


def test_matched_beats_window_on_weak_long_bursts():
    quiet = _stream(8000, [], 0, seed=9)
    onsets = [(1000 + 700 * k) * R for k in range(10)]
    det = _stream(8000, [(o, 5 + 2 * k) for k, o in enumerate(onsets)], 0.06, seed=1)
    win = FitConfig(window=40, persist=3, neighbourhood=5.0, detector_cap=3.0, calibration_shots=500)
    mat = FitConfig(
        score="matched", matched_taus=(150.0,), neighbourhood=5.0, detector_cap=3.0, calibration_shots=500
    )
    hw, ow = _recovered(win, det, quiet, onsets)
    hm, om = _recovered(mat, det, quiet, onsets)
    assert hm >= hw + 2 and om == 0 and ow == 0


def test_matched_needs_decay_times_and_streams():
    with pytest.raises(ValueError, match="matched_taus"):
        BurstFinder(_grid(), FitConfig(score="matched"))
    quiet = _stream(2000, [], 0, seed=3)
    det = _stream(2000, [(1500 * R, 14)], 0.4, seed=4)
    cfg = FitConfig(
        score="matched",
        matched_taus=(150.0,),
        neighbourhood=5.0,
        detector_cap=3.0,
        calibration_shots=500,
        z_threshold=8.0,
    )
    f = BurstFinder(_grid(), cfg)
    f.calibrate(quiet[:500])
    s = StreamingBurstDetector(f)
    x = f._grid(det)
    fired = [t for t in range(len(x)) if s.push(x[t])]
    assert fired and 1500 * R <= min(fired) < 1500 * R + 300
