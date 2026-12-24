"""The compiled windowed decoder: exact small cases, agreement with matching, and live = batch."""

import itertools

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.stim_burst import Burst  # noqa: E402
from breakwater_qec.windowed import WindowedDecoder, _core  # noqa: E402

try:
    _core()
except ImportError:
    pytest.skip("the compiled core is not built", allow_module_level=True)

BURST = Burst(x=3, y=3, onset=2, length=2.5, tau=6, p_depol=0.08)


def memory(d=3, rounds=9, p=1e-3, task="surface_code:rotated_memory_x"):
    return stim.Circuit.generated(
        task, distance=d, rounds=rounds, after_clifford_depolarization=p, before_measure_flip_probability=p
    )


def sample(c, shots, seed=1):
    return c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)


def rate(dec, det, obs):
    return float((np.asarray(dec.decode_batch(det)) != obs).any(1).mean())


def line(n, p):
    """A repetition-code line in one round: n detectors, observable on the first error."""
    text = [f"error({p[0]}) D0 L0"]
    text += [f"error({p[i + 1]}) D{i} D{i + 1}" for i in range(n - 1)]
    text += [f"error({p[n]}) D{n - 1}"]
    text += [f"detector({i}, 0, 0) D{i}" for i in range(n)]
    return stim.DetectorErrorModel("\n".join(text))


def test_every_syndrome_of_a_line_is_decoded_optimally():
    # On a line each syndrome has exactly two explanations, so union-find must pick the likelier one.
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = 6
        p = rng.uniform(0.01, 0.3, n + 1)
        dec = WindowedDecoder(line(n, p), correlated=False, aware=False)
        best: dict[tuple, tuple] = {}
        for err in itertools.product((0, 1), repeat=n + 1):
            syn = tuple(err[i] ^ err[i + 1] for i in range(n))
            pr = float(np.prod([q if e else 1 - q for e, q in zip(err, p, strict=True)]))
            if pr > best.get(syn, (0, 0))[0]:
                best[syn] = (pr, err[0])
        syns = np.array(list(best))
        want = np.array([v[1] for v in best.values()])
        got = dec.decode_batch(syns)[:, 0]
        cost = np.log((1 - p) / p)
        for s, w, g in zip(syns, want, got, strict=True):
            if w != g:  # union-find grows clusters evenly, so it may only err between near-ties
                first = np.concatenate([[0], np.cumsum(s) % 2])
                alt = [abs(float(cost @ first)), abs(float(cost @ (1 - first)))]
                assert abs(alt[0] - alt[1]) < 0.5 * max(alt)


def test_corrections_always_explain_the_syndrome():
    # A single error is always decoded to an equivalent one.
    c = memory(5, 7)
    dem = c.detector_error_model(decompose_errors=True)
    dec = WindowedDecoder(c, aware=False)
    det, obs = [], []
    for inst in dem.flattened():
        if inst.type == "error":
            d, o = np.zeros(c.num_detectors, bool), np.zeros(1, bool)
            for t in inst.targets_copy():
                if t.is_relative_detector_id():
                    d[t.val] ^= True
                elif t.is_logical_observable_id():
                    o[t.val] ^= True
            det.append(d)
            obs.append(o)
    assert (dec.decode_batch(np.array(det)) == np.array(obs)).all()


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "surface_code:unrotated_memory_z"])
def test_accuracy_is_close_to_matching(task):
    c = memory(5, 12, p=4e-3, task=task)
    det, obs = sample(c, 20_000)
    pm = rate(bw.burst_matching(c), det, obs)
    pm_plain = rate(bw.burst_matching(c, correlated=False), det, obs)
    assert rate(WindowedDecoder(c, aware=False), det, obs) < 1.4 * pm
    assert rate(WindowedDecoder(c, aware=False), det, obs) < pm_plain
    assert rate(WindowedDecoder(c, correlated=False), det, obs) < 1.4 * pm_plain


def test_a_burst_is_found_without_a_trigger_and_quiet_shots_keep_quiet_weights():
    c = memory(5, 15)
    dec = WindowedDecoder(c, burst=BURST, quiet_switch_rate=0.02)
    det, obs = sample(bw.add_bursts(c, burst=BURST), 20_000)
    assert rate(dec, det, obs) < 0.85 * rate(WindowedDecoder(c, aware=False), det, obs)
    qdet, _ = sample(c, 20_000, seed=9)
    dec.decode_batch(qdet)
    assert (dec.last_choice >= 0).mean() < 0.03
    assert sum(x is not None for x in dec.locate(det[:500])) > 100


@pytest.mark.parametrize("window,commit", [(None, None), (4, 1), (6, 4), (5, 5), (99, 99)])
def test_live_decoding_equals_batch_decoding(window, commit):
    c = memory(3, 14, p=4e-3)
    dec = WindowedDecoder(c, burst=BURST, window=window, commit=commit, calibration_shots=2000)
    det, _ = sample(bw.add_bursts(c, burst=BURST), 300)
    batch = dec.decode_batch(det)
    for shot, want in zip(det, batch, strict=True):
        dec.reset()
        commits = [dec.push(shot[ids]) for ids in dec.round_detectors]
        assert (dec.observables == want).all()
        assert commits[-1] is not None
        assert (np.bitwise_xor.reduce([x.flips for x in commits if x], axis=0) == want).all()


def test_decoding_does_not_depend_on_earlier_shots():
    c = memory(5, 10, p=8e-3)
    dec = WindowedDecoder(c, burst=BURST, calibration_shots=2000)
    det, _ = sample(c, 400)
    a = dec.decode_batch(det)
    dec.push(det[0][dec.round_detectors[0]])  # a shot left unfinished
    b = dec.decode_batch(det[::-1])[::-1]
    assert (a == b).all()


def test_only_past_rounds_are_used():
    c = memory(3, 20)
    dec = WindowedDecoder(c, burst=BURST, window=6, commit=3, calibration_shots=2000)
    det, _ = sample(bw.add_bursts(c, burst=BURST), 50)
    changed = det.copy()
    late = np.concatenate(dec.round_detectors[6:])
    changed[:, late] ^= np.random.default_rng(0).random((50, len(late))) < 0.3
    for x, y in zip(det, changed, strict=True):
        out = []
        for shot in (x, y):
            dec.reset()
            out.append([dec.push(shot[i]) for i in dec.round_detectors[:6]][-1])
        assert (out[0].flips == out[1].flips).all() and out[0].burst == out[1].burst


def test_error_model_input_and_refusals():
    c = memory(3, 8)
    det, obs = sample(bw.add_bursts(c, burst=BURST), 5000)
    dem = c.detector_error_model(decompose_errors=True)
    assert rate(WindowedDecoder(dem, burst=BURST), det, obs) < 1.3 * rate(
        WindowedDecoder(c, aware=False), det, obs
    )
    with pytest.raises(bw.UnmatchableModelError):
        WindowedDecoder(memory(3, 6, task="color_code:memory_xyz"))
    with pytest.raises(ValueError, match="detection events"):
        WindowedDecoder(c, aware=False).decode_batch(det[:, 1:])
    with pytest.raises(ValueError, match="commit"):
        WindowedDecoder(c, window=3, commit=4)
    with pytest.raises(TypeError, match="p_depol"):
        WindowedDecoder(c, p_depol=0.1)
    dec = WindowedDecoder(c, aware=False)
    with pytest.raises(ValueError, match="number of detectors"):
        dec.push(np.zeros(99, bool))
    for ids in dec.round_detectors:
        dec.push(np.zeros(len(ids), bool))
    with pytest.raises(ValueError, match="reset"):
        dec.push([])


def test_core_rejects_inconsistent_graphs():
    dec = WindowedDecoder(memory(3, 4))
    head, arrays = dec._args
    for i, bad in ((1, 10**6), (2, -5), (7, 10**6)):
        arr = [np.array(a) for a in arrays]
        arr[i].flat[0] = bad
        with pytest.raises(ValueError, match="inconsistent"):
            _core().make(*head[:5], dec.window, dec.commit, head[5], 1.0, *map(np.ascontiguousarray, arr))


def test_unmatchable_errors_that_only_later_candidates_raise_are_refused():
    # Noiseless color code: the quiet model and the first candidates (over before the shot) have no errors.
    c = stim.Circuit.generated("color_code:memory_xyz", distance=5, rounds=6)
    brief = Burst(x=2, y=2, length=2, tau=4, p_depol=0.05, duration=3)
    with pytest.raises(bw.UnmatchableModelError):
        WindowedDecoder(c, burst=brief, threshold=0.0)


def test_no_settings_searches_a_range_of_bursts():
    c = memory(5, 15)
    dec = WindowedDecoder(c)
    det, obs = sample(bw.add_bursts(c, burst=Burst(x=5, y=5, length=4, tau=6, p_depol=0.12)), 20_000)
    assert rate(dec, det, obs) < 0.9 * rate(WindowedDecoder(c, aware=False), det, obs)
    qdet, _ = sample(c, 50_000, seed=9)
    dec.decode_batch(qdet)
    assert (dec.last_choice >= 0).mean() < 1e-3
