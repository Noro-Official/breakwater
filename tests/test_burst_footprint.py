"""The footprint requirement separates broad bursts from local blips, without Stim (a synthetic chain)."""

import numpy as np

from breakwater_qec.burst_fit import BurstFinder, DetectorGrid, FitConfig, data_threshold

S, R = 28, 50


def _grid():
    xy = np.stack([np.arange(S, dtype=float), np.zeros(S)], 1)
    return DetectorGrid(xy=xy, index=np.arange(R * S).reshape(R, S), types=np.array(["XZ"] * S))


def _stream(shots=6000, blips=60, bursts=((1500, 14), (4200, 7)), p=0.03, seed=0):
    rng = np.random.default_rng(seed)
    T = shots * R
    prob = np.full((T, S), p)
    for _ in range(blips):  # one leaked qubit: two adjacent detectors for 40 rounds
        t0, d = int(rng.integers(30000, T - 100)), int(rng.integers(0, S - 1))
        prob[t0 : t0 + 40, d : d + 2] = 0.5
    t = np.arange(800)[:, None]
    for shot, c in bursts:  # broad burst: 4-detector decay length, 150-round decay
        t0 = shot * R
        r = np.abs(np.arange(S) - c)[None, :]
        prob[t0 : t0 + 800] = np.minimum(0.5, prob[t0 : t0 + 800] + 0.4 * np.exp(-t / 150) * np.exp(-r / 4))
    x = rng.random((T, S)) < prob
    return x.reshape(shots, R * S), [b[0] * R for b in bursts]


def _find(cfg, det):
    f = BurstFinder(_grid(), cfg)
    for a in range(0, len(det), 500):
        f.feed(det[a : a + 500])
    return f.finish()


def _thr(cfg, det):
    chunks = (det[a : a + 500] for a in range(0, len(det), 500))
    return data_threshold(_grid(), chunks, target_rounds=det.shape[0] * R, false_alarms=0.05, cfg=cfg)[
        "threshold"
    ]


def test_local_blips_pass_the_plain_score_but_not_the_footprint_rule():
    det, starts = _stream()
    plain = FitConfig(window=10, persist=3, neighbourhood=2.5, calibration_shots=500)
    plain.z_threshold = 6.5
    ev_plain = _find(plain, det)
    assert len(ev_plain) > 20  # the blips are found, as in the Google trial

    wide = FitConfig(window=10, persist=3, neighbourhood=5.0, calibration_shots=500, detector_cap=3.0)
    quiet, _ = _stream(seed=9, bursts=())  # bursts are about 1 per 3e9 rounds: calibrate on burst-free data
    wide.z_threshold = _thr(wide, quiet)
    ev = _find(wide, det)
    assert len(ev) == 2
    for e, s0 in zip(sorted(ev, key=lambda e: e.start), starts):
        assert abs(e.start - s0) < 200


def test_streaming_detector_applies_the_same_rule():
    from breakwater_qec.burst_fit import StreamingBurstDetector

    det, starts = _stream(shots=2000, blips=30, bursts=((1500, 14),))
    cfg = FitConfig(
        window=10, persist=3, neighbourhood=5.0, calibration_shots=500, detector_cap=3.0, z_threshold=5.0
    )
    f = BurstFinder(_grid(), cfg)
    f.calibrate(det[:500])
    s = StreamingBurstDetector(f)
    x = f._grid(det)
    fired = [t for t in range(len(x)) if s.push(x[t])]
    assert fired and min(fired) >= starts[0] and min(fired) < starts[0] + 100
    assert all(t >= starts[0] for t in fired)
