"""Unit tests on synthetic data: pairing, order invariance, null contrasts and information labels."""

import numpy as np
import pytest

from breakwater_qec import (
    EventBank,
    InformationSet,
    IntegrityError,
    QuietBaseline,
    Status,
    StratifiedEventBootstrap,
    TaskTable,
    contrast,
    decoder,
)


def _bank(n=60, strata=3, seed=0):
    rng = np.random.default_rng(seed)
    return EventBank(stratum=rng.integers(0, strata, n), pool_counts=np.array([500, 300, 200]), sha256="test")


def _table(n, arms, shots=1000, seed=1):
    rng = np.random.default_rng(seed)
    hist, sh = {}, {}
    for arm, p in arms.items():
        for dec in ("D0", "F"):
            for mode in ("Z", "X"):
                fails = rng.binomial(shots, rng.uniform(0.5 * p, 1.5 * p, n))
                h = np.zeros((n, 4), dtype=np.int64)
                h[:, 0], h[:, 3] = shots - fails, fails
                hist[(arm, dec, mode)] = h
                sh[(arm, dec, mode)] = np.full(n, shots)
    return TaskTable(n=n, hist=hist, shots=sh)


QUIET = QuietBaseline(point={(d, m): 1e-4 for d in ("D0", "F") for m in ("Z", "X")})


def test_identical_arms_give_a_null_contrast():
    bank = _bank()
    t = _table(bank.n, {"a": 0.02})
    t.hist.update({("b",) + k[1:]: v.copy() for k, v in list(t.hist.items())})
    t.shots.update({("b",) + k[1:]: v.copy() for k, v in list(t.shots.items())})
    c = contrast(
        t, StratifiedEventBootstrap(bank, n_boot=500, seed=3), "a", "b", "D0", QUIET, baseline_draws=False
    )
    assert c.diff == 0.0 and c.diff_ci == [0.0, 0.0] and c.ratio == pytest.approx(1.0)
    assert c.status is Status.UNRESOLVED


def test_clear_difference_is_resolved_in_the_right_direction():
    bank = _bank()
    t = _table(bank.n, {"worse": 0.05, "better": 0.01})
    c = contrast(
        t,
        StratifiedEventBootstrap(bank, n_boot=500, seed=3),
        "worse",
        "better",
        "D0",
        QUIET,
        baseline_draws=False,
    )
    assert c.status is Status.B_LOWER and c.diff > 0


def test_point_estimate_does_not_depend_on_event_order():
    bank = _bank()
    t = _table(bank.n, {"a": 0.03})
    perm = np.random.default_rng(9).permutation(bank.n)
    bank2 = EventBank(stratum=bank.stratum[perm], pool_counts=bank.pool_counts, sha256="test")
    t2 = TaskTable(
        n=bank.n, hist={k: v[perm] for k, v in t.hist.items()}, shots={k: v[perm] for k, v in t.shots.items()}
    )
    p1 = StratifiedEventBootstrap(bank, n_boot=10).point(t.risk("a", "D0", "Z"))
    p2 = StratifiedEventBootstrap(bank2, n_boot=10).point(t2.risk("a", "D0", "Z"))
    assert p1 == pytest.approx(p2, rel=1e-12)


def test_unpaired_comparison_is_refused():
    bank = _bank()
    t = _table(bank.n, {"a": 0.02, "b": 0.02})
    t.shots[("b", "D0", "X")][7] = 0
    with pytest.raises(IntegrityError, match="not event-paired"):
        contrast(t, StratifiedEventBootstrap(bank, n_boot=50), "a", "b", "D0", QUIET, baseline_draws=False)


def test_oracle_results_are_never_deployable():
    assert decoder("F").information is InformationSet.ORACLE
    assert not decoder("FC").deployable and decoder("D0C").deployable
    bank = _bank()
    t = _table(bank.n, {"a": 0.03, "b": 0.02})
    c = contrast(t, StratifiedEventBootstrap(bank, n_boot=50), "a", "b", "F", QUIET, baseline_draws=False)
    assert not c.deployable and c.decoder.label == "F [oracle]"


def test_unregistered_decoder_is_an_error():
    with pytest.raises(KeyError, match="unregistered"):
        decoder("MyNewDecoder")


def test_effect_mixing_oracle_and_background_is_not_deployable():
    from breakwater_qec.estimands import excess_effect

    bank = _bank()
    t = _table(bank.n, {"a": 0.03})
    e = excess_effect(
        t, StratifiedEventBootstrap(bank, n_boot=50), QUIET, "F - D0", [(1.0, "a", "F"), (-1.0, "a", "D0")]
    )
    assert [d.name for d in e.decoders] == ["F", "D0"] and not e.deployable


def test_endpoints_read_the_right_histogram_bins():
    t = TaskTable(
        n=1, hist={("a", "D0", "X"): np.array([[90, 4, 5, 1]])}, shots={("a", "D0", "X"): np.array([100])}
    )
    assert t.risk("a", "D0", "X", "any")[0] == 0.10
    assert t.risk("a", "D0", "X", "obs0")[0] == 0.05
    assert t.risk("a", "D0", "X", "obs1")[0] == 0.06


def test_within_event_resampling_keeps_points_and_widens_intervals():
    bank = _bank(n=200)
    t = _table(bank.n, {"a": 0.004, "b": 0.002}, shots=256)
    boot = StratifiedEventBootstrap(bank, n_boot=800, seed=5)
    c0 = contrast(t, boot, "a", "b", "D0", QUIET, baseline_draws=False)
    c1 = contrast(t, boot, "a", "b", "D0", QUIET, baseline_draws=False, within_event="binomial")
    assert c0.diff == c1.diff
    assert (c1.diff_ci[1] - c1.diff_ci[0]) > (c0.diff_ci[1] - c0.diff_ci[0])
    again = contrast(t, boot, "a", "b", "D0", QUIET, baseline_draws=False, within_event="binomial")
    assert again.diff_ci == c1.diff_ci  # reproducible


def test_coupling_detects_shared_and_independent_shots():
    pytest.importorskip("breakwater_pacer")
    from breakwater_pacer.coupling import measure

    rng = np.random.default_rng(0)
    indep = [(rng.random(4000) < 0.1, rng.random(4000) < 0.1) for _ in range(20)]
    shared = []
    for _ in range(20):
        a = rng.random(4000) < 0.1
        b = a.copy()
        flip = rng.random(4000) < 0.02
        b[flip] = ~b[flip]
        shared.append((a, b))
    assert abs(measure(indep, "i").ratio - 1) < 0.05 and abs(measure(indep, "i").phi_within_task) < 0.02
    assert measure(shared, "s").ratio > 5 and measure(shared, "s").phi_within_task > 0.8
