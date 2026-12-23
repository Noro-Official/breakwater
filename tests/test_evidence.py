"""The evidence check: right on cases with a known answer, calibrated, and better than scoring events alone."""

import itertools

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.burst_decode import BurstAwareDecoder as Search  # noqa: E402
from breakwater_qec.burst_decode import default_candidates, default_templates  # noqa: E402

try:
    from breakwater_qec import _core
    from breakwater_qec.evidence import SCALE, Evidence
except ImportError:
    pytest.skip("the compiled core is not built", allow_module_level=True)

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)


def memory(d=5, rounds=12, task="surface_code:rotated_memory_x"):
    return stim.Circuit.generated(task, distance=d, rounds=rounds, **NOISE)


class Line:
    """A repetition-code line of n detectors: every syndrome has exactly two explanations."""

    def __init__(self, probabilities):
        import scipy.sparse as sp

        n = len(probabilities) - 1
        H = np.zeros((n, n + 1), np.uint8)
        for e in range(n + 1):
            H[[x for x in (e - 1, e) if 0 <= x < n], e] = 1
        self.edges = type("E", (), {"H": sp.csc_matrix(H)})
        self.p = np.asarray(probabilities, float)
        self.num_detectors, self.n_edges, self.H = n, n + 1, H

    def edge_probabilities(self, burst):
        return self.p


def test_evidence_is_the_likelihood_ratio_of_the_best_explanations():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 6
        line = Line(rng.uniform(0.01, 0.1, n + 1))
        bursts = [np.clip(line.p * rng.uniform(1, 5, n + 1), 0, 0.45) for _ in range(3)]
        ev = Evidence.build(line, 3)
        for k, q in enumerate(bursts):
            ev.add(k, q)
        errors = np.array(list(itertools.product((0, 1), repeat=n + 1)), np.uint8)
        syndromes = errors @ line.H.T % 2

        def loglik(p):
            return errors @ np.log(p) + (1 - errors) @ np.log(1 - p)  # noqa: B023

        all_ll = np.array([loglik(line.p), *(loglik(q) for q in bursts)])
        shots = np.unique(syndromes, axis=0)
        arg, got = ev(shots)
        exact = 0
        for s, k, v in zip(shots, arg, got, strict=True):
            best = all_ll[:, (syndromes == s).all(1)].max(1)
            want = best[1:].max() - best[0]
            exact += abs(v - want) < 0.05 and abs(best[1 + k] - best[1:].max()) < 0.05
        assert exact >= 0.9 * len(shots)  # union-find finds the likelier explanation in nearly every case


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "repetition_code:memory"])
def test_false_alarm_rate_is_the_one_asked_for(task):
    c = memory(5, 15, task)
    if "repetition" in task:
        c = bw.with_line_coords(c)
    for rate in (0.1, 0.02, 1e-3):
        dec = bw.BurstAwareDecoder(c, quiet_switch_rate=rate)
        det = c.compile_detector_sampler(seed=5).sample(200_000)
        dec.decode_batch(det)
        assert rate / 2 < (dec.last_choice >= 0).mean() < 2 * rate


def test_better_than_scoring_events_alone_at_the_same_rate():
    c = memory(7, 21)
    model = bw.drop_in.burst_model(c)
    templates = default_templates(model)
    kw = dict(
        candidates=default_candidates(model, templates), model=model, correlated=True, quiet_switch_rate=1e-4
    )
    new, old = Search(c, templates, confirm=True, **kw), Search(c, templates, confirm=False, **kw)
    found, failed = np.zeros(2), np.zeros(2)
    for i, (x, y) in enumerate(((4, 5), (8, 9), (11, 4))):
        b = bw.Burst(x=x, y=y, onset=2, length=2.5, tau=10, p_depol=0.1)
        s = bw.add_bursts(c, burst=b).compile_detector_sampler(seed=i)
        det, obs = s.sample(10_000, separate_observables=True)
        for j, dec in enumerate((new, old)):
            failed[j] += (dec.decode_batch(det) != obs).any(1).sum()
            found[j] += (dec.last_choice >= 0).mean() / 3
    assert found[0] > 1.15 * found[1]
    assert failed[0] < failed[1]


def test_a_shot_is_decoded_the_same_whatever_is_decoded_with_it():
    c = memory()
    dec = bw.BurstAwareDecoder(c)
    s = bw.add_bursts(c, burst=bw.Burst(x=5, y=5, onset=1, length=3, tau=6, p_depol=0.12))
    det = s.compile_detector_sampler(seed=3).sample(400)
    a = dec.decode_batch(det)
    assert (np.concatenate([dec.decode_batch(det[i : i + 7]) for i in range(0, 400, 7)]) == a).all()
    assert (dec.decode_batch(det[::-1])[::-1] == a).all()


def test_works_without_the_compiled_core(monkeypatch):
    c = memory(3, 6)
    with_core = Search(c, bw.Burst(x=0, y=0, length=2, tau=5, p_depol=0.05), confirm=False)
    det = c.compile_detector_sampler(seed=1).sample(500)
    k, v = with_core.best(det)
    import breakwater_qec

    monkeypatch.setitem(__import__("sys").modules, "breakwater_qec._core", None)
    monkeypatch.delattr(breakwater_qec, "_core", raising=False)
    k2, v2 = with_core.best(det)
    assert np.allclose(v, v2, atol=1e-3) and (k == k2).mean() > 0.99
    plain = bw.BurstAwareDecoder(c)
    assert plain.decoder.evidence is None and plain.decode_batch(det).shape == (500, 1)


def test_core_checks_its_buffers():
    dec = bw.BurstAwareDecoder(memory(3, 5))
    e = dec.decoder.evidence
    a = np.zeros(2, np.int32)
    with pytest.raises(ValueError, match="do not match"):
        _core.explain(e._graph, b"\0" * 3, e._gain, e._base, a, a.copy(), 1)
    with pytest.raises(ValueError, match="do not match"):
        _core.score(b"\0" * 3, dec.decoder._llr, dec.decoder._base, a, np.zeros(2, np.float32))
    assert SCALE > 0


def test_small_cache_keeps_its_matchers_between_batches():
    """A batch that needs more matchers than fit rebuilds only the ones that did not fit."""
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=9,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    burst = bw.Burst(x=3, y=3, onset=1, length=2.5, tau=4.5, p_depol=0.1)
    det = bw.add_bursts(c, burst=burst).compile_detector_sampler(seed=1).sample(3000)
    small, large = (bw.BurstAwareDecoder(c, cache_size=n) for n in (6, None))
    first = small.decode_batch(det)
    assert np.array_equal(first, large.decode_batch(det))
    needed = len(np.unique(small.last_choice[small.last_choice >= 0]))
    assert needed > 6
    model, built = small.decoder.model, []
    make = model.decoder
    model.decoder = lambda *a, **k: built.append(1) or make(*a, **k)
    assert np.array_equal(small.decode_batch(det), first)
    assert len(built) == needed - 6


@pytest.mark.parametrize("p", [1e-6, 1e-5, 1e-4])
def test_bursts_are_found_when_there_is_little_noise(p):
    """Too few burst-free shots pass the screen to fit a threshold; detection must not switch itself off."""
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=9,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
    )
    burst = bw.Burst(x=3, y=3, onset=0, length=2.5, tau=4.5, p_depol=0.1)
    det = bw.add_bursts(c, burst=burst).compile_detector_sampler(seed=1).sample(5000)
    dec = bw.BurstAwareDecoder(c)
    assert np.isfinite(dec.decoder.evidence_threshold)
    dec.decode_batch(det)
    assert (dec.last_choice >= 0).mean() > 0.2
    dec.decode_batch(c.compile_detector_sampler(seed=2).sample(100_000))
    assert (dec.last_choice >= 0).mean() < 3e-4
