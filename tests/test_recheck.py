"""Second opinions for uncertain shots, evidence shared between consecutive shots, and the default search."""

import itertools

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.recheck import GapMatcher  # noqa: E402

BURST = bw.Burst(x=5, y=5, onset=2, length=3, tau=8, p_depol=0.12)


def memory(d=5, r=10, task="surface_code:rotated_memory_x", p=1e-3):
    return stim.Circuit.generated(
        task, distance=d, rounds=r, after_clifford_depolarization=p, before_measure_flip_probability=p
    )


def shots(circuit, n, seed):
    return circuit.compile_detector_sampler(seed=seed).sample(n, separate_observables=True)


def needs_core():
    pytest.importorskip("breakwater_qec._core")


class Perfect:
    """A slow decoder that is always right, which shows exactly which shots were sent to it."""

    def __init__(self, answers):
        self.answers, self.seen = answers, 0

    def __call__(self, dem):
        return self

    def decode_batch(self, det):
        self.seen += len(det)
        return np.array([self.answers[x.tobytes()] for x in np.asarray(det, np.uint8)])


def test_gap_equals_brute_force():
    dem = stim.DetectorErrorModel("""
        error(0.10) D0 L0
        error(0.05) D0 D1
        error(0.02) D1 D2
        error(0.20) D2
        error(0.03) D1 ^ D2
        error(0.01) D0
    """)
    # components of a decomposed error count as edges of their own, as in PyMatching
    p = {(0, "L"): 0.10, (0, 1): 0.05, (1, 2): 0.02, (2,): 0.20, (1,): 0.03, (0,): 0.01}
    p[(2,)] = 0.20 * 0.97 + 0.03 * 0.80
    cost = {k: np.log((1 - v) / v) for k, v in p.items()}
    best = {}
    for pick in itertools.product((0, 1), repeat=len(cost)):
        det, flip, w = [0, 0, 0], 0, 0.0
        for on, k in zip(pick, cost, strict=True):
            if on:
                w += cost[k]
                for t in k:
                    if t == "L":
                        flip ^= 1
                    else:
                        det[t] ^= 1
        key = (tuple(det), flip)
        best[key] = min(best.get(key, np.inf), w)
    m = GapMatcher(dem)
    for det in itertools.product((0, 1), repeat=3):
        if any(det):
            for a in (0, 1):
                want = best[det, 1 - a] - best[det, a]
                assert m.gaps(np.array([det]), np.array([[a]]))[0] == pytest.approx(want, abs=1e-3)
    assert np.isinf(m.gaps(np.zeros((1, 3)), np.zeros((1, 1)))[0])


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:unrotated_memory_x"])
def test_most_failures_are_among_the_few_uncertain_shots(task):
    c = memory(5, 10, task, 3e-3)
    model = bw.drop_in.burst_model(c)
    det, obs = shots(c, 40_000, 3)
    pred = model.matching(None, correlated=True).decode_batch(det)
    unsure = GapMatcher(model.detector_error_model(None)).gaps(det, pred) < 3
    wrong = (pred != obs)[:, 0]
    assert unsure.mean() < 0.03
    assert wrong[unsure].sum() > 0.5 * wrong.sum()


def test_only_uncertain_shots_are_decoded_again():
    c = memory()
    det, obs = shots(bw.add_bursts(c, burst=BURST), 4000, 1)
    right = Perfect({d.tobytes(): o for d, o in zip(det.astype(np.uint8), obs, strict=True)})
    plain = bw.BurstAwareDecoder(c)
    dec = bw.BurstAwareDecoder(c, recheck=right)
    before, after = plain.decode_batch(det), dec.decode_batch(det)
    again = dec.last_rechecked
    assert 0 < again.sum() == right.seen < 0.2 * len(det)
    assert (after[again] == obs[again]).all() or len(set(map(bytes, det.astype(np.uint8)))) < len(det)
    assert (after[~again] == before[~again]).all()
    assert (dec.last_choice == plain.last_choice).all()
    assert (after != obs).sum() < (before != obs).sum()
    assert (
        bw.BurstAwareDecoder(c, recheck=right, recheck_gap=-1e9).decode_batch(det).tolist() == before.tolist()
    )


def test_recheck_with_tesseract():
    pytest.importorskip("tesseract_decoder")
    c = memory(3, 6)
    det, obs = shots(
        bw.add_bursts(c, burst=bw.Burst(x=3, y=3, onset=1, length=2, tau=5, p_depol=0.1)), 3000, 2
    )
    dec = bw.BurstAwareDecoder(c, recheck="tesseract")
    assert dec.decode_batch(det).shape == obs.shape and dec.last_rechecked.any()


def test_recheck_refuses_what_it_cannot_do():
    c = memory(3, 3)
    with pytest.raises(ValueError, match="needs the matching decoder"):
        bw.BurstAwareDecoder(c, decoder=lambda dem: None, recheck="tesseract")
    with pytest.raises(ValueError, match="without reaching a boundary"):
        GapMatcher(stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.1) D0\nerror(0.1) D1"))


def chain(c, runs, n, seed):
    """`n` consecutive burst shots with one fading burst: runs x n x detectors."""
    r = bw.drop_in.burst_model(c).rounds()
    out = []
    for s in range(n):
        b = bw.Burst(x=5, y=5, onset=-s * r, length=2.5, tau=400, p_depol=0.05)
        out.append(shots(bw.add_bursts(c, burst=b), runs, seed + s)[0])
    return np.stack(out, 1)


def test_consecutive_shots_share_evidence():
    needs_core()
    c = memory()
    quiet = shots(c, 200 * 20, 5)[0].reshape(200, 20, -1)
    det = np.concatenate([quiet, chain(c, 200, 15, 50)], 1)
    alone, linked = bw.BurstAwareDecoder(c), bw.BurstAwareDecoder(c, burst_lasts=30)
    found = {}
    for name, dec in (("alone", alone), ("linked", linked)):
        on = []
        for run in det:
            dec.decode_batch(run)
            on.append(dec.last_choice >= 0)
        found[name] = np.array(on)
    assert found["linked"][:, :20].mean() < 2e-3
    assert found["linked"][:, 20:].mean() > 1.3 * found["alone"][:, 20:].mean()


def test_linked_shots_never_use_later_ones():
    needs_core()
    c = memory()
    det = chain(c, 1, 15, 90)[0]
    dec = bw.BurstAwareDecoder(c, burst_lasts=30)
    dec.decode_batch(det)
    whole = dec.last_choice
    for n in (1, 5, 10):
        dec.decode_batch(det[:n])
        assert (dec.last_choice == whole[:n]).all()


def test_linked_shots_keep_the_false_alarm_rate():
    needs_core()
    c = memory()
    dec = bw.BurstAwareDecoder(c, burst_lasts=30, quiet_switch_rate=1e-3)
    dec.decode_batch(shots(c, 200_000, 6)[0])
    assert (dec.last_choice >= 0).mean() < 2e-3


def test_burst_lasts_is_checked():
    c = memory(3, 3)
    with pytest.raises(ValueError, match="number of shots"):
        bw.BurstAwareDecoder(c, burst_lasts=0.5)
    with pytest.raises(ValueError, match="needs matching"):
        bw.BurstAwareDecoder(c, burst_lasts=30, threshold=5.0)


def test_default_search_covers_tiny_and_large_bursts():
    from breakwater_qec.burst_decode import default_templates

    c = memory()
    unit = bw.drop_in.neighbour_spacing(c)
    lengths = {round(t.length / unit, 2) for t in default_templates(bw.drop_in.burst_model(c))}
    assert lengths == {1.5, 4.0}
    dec = bw.BurstAwareDecoder(c)
    assert len(dec.candidates) < 100
    tiny = bw.Burst(x=5, y=5, onset=2, length=0.6 * unit, tau=10, p_depol=0.6)
    wide = bw.Burst(x=5, y=5, onset=2, length=4 * unit, tau=10, p_depol=0.1)
    for b, least in ((tiny, 0.1), (wide, 0.5)):
        dec.decode_batch(shots(bw.add_bursts(c, burst=b), 3000, 8)[0])
        assert (dec.last_choice >= 0).mean() > least
