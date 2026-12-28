"""Memory across shots: valid evidence, few false alarms, causal, and better than one shot at a time."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402
from breakwater_qec.stream import tilt  # noqa: E402

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
ROUNDS = 9


@pytest.fixture(scope="module")
def circuit():
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=ROUNDS, **NOISE)


@pytest.fixture(scope="module")
def dec(circuit):
    return bw.StreamDecoder(circuit, calibration_shots=20_000)


def record(circuit, records, shots, lead, seed=0, **strength):
    b0 = Burst(x=3, y=3, onset=lead * ROUNDS, length=2.5, tau=300, **strength)
    det, obs = [], []
    for i in range(shots):
        c = add_burst(circuit, b0.shifted(i * ROUNDS)) if i >= lead else circuit
        x, o = c.compile_detector_sampler(seed=seed + i).sample(records, separate_observables=True)
        det.append(x), obs.append(o)
    return np.stack(det, 1), np.stack(obs, 1)


def test_tilt_makes_the_mean_one():
    s = np.random.default_rng(0).normal(
        -1.0, 2.0, (200_000, 1)
    )  # mean(exp(b s)) = exp(-b + 2 b^2) = 1 at b = 1/2
    b = tilt(s)
    assert b[0] == pytest.approx(0.5, abs=0.02)
    assert np.exp(b * s).mean() == pytest.approx(1.0, abs=1e-6)


def test_tilt_never_exceeds_one():
    assert tilt(np.full((10, 2), -1.0)).tolist() == [1.0, 1.0]


def test_ordinary_shots_rarely_raise_an_alarm(circuit):
    # Alarms come in clumps, so the rate needs the full calibration and many shots to show.
    dec = bw.StreamDecoder(circuit)
    for offline in (False, True):
        rates = []
        for seed in range(3, 7):
            x = circuit.compile_detector_sampler(seed=seed).sample(200_000).reshape(200, 1000, -1)
            dec.reset()
            rates.append((dec.choose(x, offline) >= 0).mean())
        assert np.mean(rates) <= 4e-4  # asked for 1e-4
        assert 1 <= dec.alarm[offline] <= 1e4
        for level in (10, 100, 1000):
            assert (dec.last_evidence > level).mean() <= 1 / level


def test_fewer_failures_than_one_shot_at_a_time(circuit, dec):
    det, obs = record(circuit, 1500, 25, 3, p_phase=0.05, seed=40)
    flat = det.reshape(-1, det.shape[2])
    single = (dec.single.decode_batch(flat).reshape(obs.shape) != obs).sum()
    dec.reset()
    online = (dec.decode_batch(det) != obs).sum()
    alarms = dec.last_choice >= 0
    dec.reset()
    offline = (dec.decode_batch(det, offline=True) != obs).sum()
    assert online < 0.93 * single
    assert offline < 0.93 * single
    assert alarms[:, 10].mean() > 0.9 and alarms[:, :3].mean() < 0.01


def test_memory_carries_over_between_calls_and_never_looks_ahead(circuit, dec):
    det, _ = record(circuit, 1, 40, 5, p_depol=0.05, seed=7)
    x = det[0]
    dec.reset()
    whole = dec.decode_batch(x).copy()
    choice = dec.last_choice.copy()
    dec.reset()
    parts = np.concatenate([dec.decode_batch(x[i : i + 7]) for i in range(0, 40, 7)])
    assert (parts == whole).all()
    dec.reset()
    assert (dec.choose(x[:20]) == choice[:20]).all()


def test_reset_forgets(circuit, dec):
    det, _ = record(circuit, 1, 30, 0, p_depol=0.05, seed=9)
    dec.reset()
    dec.choose(det[0])
    quiet = circuit.compile_detector_sampler(seed=1).sample(1)
    dec.reset()
    assert dec.choose(quiet)[0] == -1


def test_a_burst_that_has_ended_is_dropped(circuit, dec):
    det, _ = record(circuit, 200, 20, 0, p_depol=0.05, seed=21)
    quiet = circuit.compile_detector_sampler(seed=2).sample(200 * 80).reshape(200, 80, -1)
    dec.reset()
    dec.choose(det)
    assert (dec.choose(quiet)[:, 40:] >= 0).mean() < 0.02


def test_strong_evidence_keeps_the_best_candidate_first(dec):
    x = np.zeros((1, len(dec.bursts)), np.float32)
    x[0, 5], x[0, 2] = 69.0, 57.0  # both far beyond the cap
    for m in both_ways(dec, x)[0]:
        assert m.argmax() == 5 and m[5] > 1e4 * m[2]


def both_ways(dec, x, later=None, backward=False):
    """The compiled step and the NumPy one, on the same scores: (memories, later, arg, value)."""
    core, out = dec._core, []
    try:
        for c in (core, None):
            dec._core = c
            m = np.ones(x.shape[1], np.float32)
            w = np.empty((0, x.shape[1]), np.float32) if later is None else later.copy()
            arg, value = dec._carry(x, m, w, backward)
            out.append((m, w, arg, value))
    finally:
        dec._core = core
    return list(zip(*out, strict=True))


@pytest.mark.parametrize("scale", [0.5, 8.0, 60.0])
def test_the_compiled_step_matches_numpy(dec, scale):
    if dec._core is None:
        pytest.skip("the compiled core is not built")
    x = np.random.default_rng(4).normal(-0.5, scale, (300, len(dec.bursts))).astype(np.float32)
    (m0, m1), (w0, w1), _, _ = both_ways(dec, x, np.empty((200, x.shape[1]), np.float32), backward=True)
    np.testing.assert_allclose(m0, m1, rtol=2e-3, atol=1e-30)
    np.testing.assert_allclose(w0, w1, rtol=2e-3, atol=1e-30)
    _, _, (a0, a1), (v0, v1) = both_ways(dec, x[:200], w1)
    assert (a0 == a1).mean() > 0.99
    np.testing.assert_allclose(v0, v1, rtol=2e-3, atol=1e-30)


def test_calibration_on_the_device_removes_false_alarms(circuit):
    noisier = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=ROUNDS,
        after_clifford_depolarization=2.5e-3,
        before_measure_flip_probability=2.5e-3,
    )
    d = bw.StreamDecoder(circuit, calibration_shots=20_000)
    x = noisier.compile_detector_sampler(seed=5).sample(100_000).reshape(100, 1000, -1)
    before = (d.choose(x) >= 0).mean()
    assert d.calibrate(noisier.compile_detector_sampler(seed=6).sample(40_000)) is d
    after = (d.choose(x) >= 0).mean()
    assert before > 0.05
    assert after < 2e-3
    det, _ = record(noisier, 200, 12, 0, p_phase=0.08, seed=60)
    d.reset()
    assert (d.choose(det)[:, 8:] >= 0).mean() > 0.8  # and real bursts are still found


def test_calibration_checks_its_input(circuit, dec):
    with pytest.raises(ValueError, match="at least 20,000"):
        dec.calibrate(np.zeros((10, circuit.num_detectors), bool))
    with pytest.raises(ValueError, match="detection events"):
        dec.calibrate(np.zeros((30_000, 3), bool))


def test_locate_last_names_the_burst(circuit, dec):
    det, _ = record(circuit, 1, 12, 0, p_phase=0.08, seed=80)
    dec.reset()
    assert dec.locate_last() is None
    dec.decode_batch(det[0])
    b = dec.locate_last()
    assert b is not None and b.p_phase > 0


def test_warns_when_a_noisier_device_looks_like_an_endless_burst():
    import warnings

    import breakwater_qec as bw

    def memory(p):
        return stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=3,
            rounds=9,
            after_clifford_depolarization=p,
            before_measure_flip_probability=p,
        )

    model, device = memory(0.008), memory(0.014)
    ordinary = device.compile_detector_sampler(seed=1).sample(25_000)
    decoder = bw.StreamDecoder(model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decoder.decode_batch(model.compile_detector_sampler(seed=2).sample(3000))
    decoder.reset()
    with pytest.warns(RuntimeWarning, match="calibrate"):
        decoder.decode_batch(ordinary[:8000])
    decoder.calibrate(ordinary)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        decoder.decode_batch(ordinary[:8000])
    assert (decoder.last_choice >= 0).mean() < 0.01
