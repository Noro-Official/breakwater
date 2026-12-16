"""breakwater_qec.theory against brute force and the published PACER numbers.

Every test names what it checks. References:

- [V14]: J. Kim, PACER V14 manuscript (2026), Secs. IV-V, equations, tables and supplementary notes as cited.
- [RT]: J. Kim, PACER Recovery Theory (2026), theorems and equations as cited.

"Brute force" means exhaustive enumeration in the test itself; "regression" means a value this implementation
computed and pinned, with no outside source.
"""

import itertools
import math

import numpy as np
import pytest

from breakwater_qec.theory import certificates as C
from breakwater_qec.theory import protection as P
from breakwater_qec.theory import summaries as S
from breakwater_qec.theory.planner import critical_tau, required_hold, seam_dead_time
from breakwater_qec.theory.strip import StripModel, fixed_hold
from breakwater_qec.theory.tracks import (
    RecoveryProfile,
    evidence,
    parity_risk,
    risk_at,
    track_error,
)


def _brute_track(q):
    tot = 0.0
    for f in itertools.product([0, 1], repeat=len(q)):
        f = np.array(f)
        tot += min(np.prod(np.where(f, q, 1 - q)), np.prod(np.where(1 - f, q, 1 - q)))
    return tot / 2


def test_theorem1_matches_brute_force_and_its_bounds():
    """[RT] Thm 1: the optimal track error equals brute force and lies within its finite bounds."""
    rng = np.random.default_rng(0)
    for n in (3, 7, 11):
        q = rng.uniform(0.02, 0.48, n)
        e = track_error(q)
        assert e.value == pytest.approx(_brute_track(q), rel=1e-12)
        assert e.lower <= e.value <= e.upper


def test_lattice_method_within_its_stated_accuracy():
    """[RT] Thm 1, lattice evaluation of E0[exp(-|S|)]: within its stated accuracy of the enumeration."""
    q = np.random.default_rng(1).uniform(0.05, 0.45, 18)
    exact = track_error(q).value  # enumeration at n = 18
    import breakwater_qec.theory.tracks as T

    old = T._ENUMERATE_MAX
    try:
        T._ENUMERATE_MAX = 5
        approx = track_error(q, rel_accuracy=1e-3)
    finally:
        T._ENUMERATE_MAX = old
    assert approx.method == "lattice"
    assert abs(approx.value / exact - 1) <= approx.rel_accuracy + 1e-12


def test_perfect_report_resolves_a_track():
    """[RT] Thm 1 edge cases: a perfect report gives e = 0, uninformative reports give I = V = 0."""
    assert track_error([0.3, 0.0, 0.4]).value == 0.0
    assert evidence([0.5, 0.5]) == (0.0, 0.0)


def test_required_hold_with_a_perfect_first_report():
    """[RT] Thm 1 edge case (q_1 = 0): one perfect report settles a track, so the planner needs one report
    and does not apply the bias law."""
    r = required_hold(RecoveryProfile.exponential(0.0, 30.0), 10, 1e-3)
    assert r.exact == 1
    assert r.fixed_bias == 1.0


def test_v14_split_floors():
    """[V14] Sec. IV.B and Table II: split floors under the T6 report channel, via [RT] Thm 1 and [V14] Eq. 5."""
    t6 = RecoveryProfile.v14_t6()
    assert risk_at(t6, 10, 9) == pytest.approx(0.03014, abs=5e-6)  # [V14] Sec. IV.B, d = 9
    assert risk_at(t6, 6, 5) == pytest.approx(0.11855, abs=5e-6)  # [V14] Table II, d = 5
    assert risk_at(t6, 8, 7) == pytest.approx(0.06340, abs=5e-6)  # d = 7, regression
    assert risk_at(t6, 12, 11) == pytest.approx(0.01302, abs=5e-6)  # d = 11, regression


def test_required_hold_under_t6():
    """Required hold under [V14]'s T6 channel ([RT] Thm 1): the T6 hold table of the Recovery Theory study
    (16/20/26 reports at d = 9, 17/21/27 at d = 15), and the finite-bound bracket contains the exact value."""
    t6 = RecoveryProfile.v14_t6()
    got = {d: [required_hold(t6, d + 1, e).exact for e in (1e-3, 1e-4, 1e-6)] for d in (9, 15)}
    assert got == {9: [16, 20, 26], 15: [17, 21, 27]}
    r = required_hold(t6, 10, 1e-3)
    assert r.bracket[0] <= r.exact <= r.bracket[1]
    assert r.fixed_bias is not None and r.asymptotic is None


def test_theorem2_finite_eps_law_beats_n_star():
    """[RT] Thm 2: the finite-eps law is within 3% of exact; bare n* gives 45-81% of exact; tau_c formula."""
    r = required_hold(RecoveryProfile.exponential(0.5, 1000.0), 10, 1e-3)
    assert abs(r.asymptotic / r.exact - 1) < 0.03
    assert 0.45 < r.n_star / r.exact < 0.81
    assert critical_tau(9) == pytest.approx(9**1.5 / math.sqrt(6 * math.log(9)))


def test_seam_dead_time_ranges():
    """Seam-fault dead time: the empirical fit 5.2 p^0.65 tau from exact strip-decoder studies (not a theorem)
    and its tested range."""
    dt = seam_dead_time(1e-3, 1e4, 25)
    assert dt.in_tested_range and dt.fit == pytest.approx(5.2 * 1e-3**0.65 * 1e4)
    assert not seam_dead_time(1e-5, 30, 10).in_tested_range


def test_strip_without_faults_matches_theorem1():
    """Strip model with no seam faults reduces to [RT] Thm 1 with [V14] Eq. 5 (Monte Carlo, 5%)."""
    prof = RecoveryProfile.exponential(0.5, 30.0)
    sm = StripModel(prof.flips(30), 0.0, m=4)
    _, cond, _ = sm.risk_curve(20000, 30, seed=1, record=[14, 29])
    assert cond == pytest.approx([risk_at(prof, 4, 15), risk_at(prof, 4, 30)], rel=0.05)


def test_strip_filter_is_exact_against_enumeration():
    """Strip-model forward filter ([RT] Secs. 1, 3, 8, seam-fault extension) equals brute-force posterior."""
    # tiny case: brute-force posterior over initial states and fault patterns
    m, n, p = 3, 3, 0.2
    q = np.array([[0.3, 0.2, 0.1], [0.4, 0.25, 0.15], [0.35, 0.3, 0.05]])
    sm = StripModel(q, p)
    r = np.array([[[0, 1, 1], [1, 1, 0], [0, 0, 1]]], np.int8)
    post = sm.filter(r)[0, -1]
    num = den = 0.0
    for s0 in itertools.product([0, 1], repeat=m):
        for faults in itertools.product([0, 1], repeat=(m - 1) * (n - 1)):
            s = np.array(s0)
            w = 1.0
            fa = np.array(faults).reshape(n - 1, m - 1)
            for t in range(n):
                if t:
                    for j in range(m - 1):
                        if fa[t - 1, j]:
                            s[j] ^= 1
                            s[j + 1] ^= 1
                    w *= np.prod(np.where(fa[t - 1], p, 1 - p))
                w *= np.prod(np.where(r[0, :, t] != s, q[:, t], 1 - q[:, t]))
            den += w
            if sum(s0) % 2:
                num += w
    assert post == pytest.approx(num / den, rel=1e-10)


def test_seam_faults_hurt_the_blind_decoder_more():
    """[RT] seam-fault extension: the seam-blind decoder ([RT] Thm 1 product) loses to the exact decoder."""
    prof = RecoveryProfile.exponential(0.5, 40.0)
    sm = StripModel(prof.flips(40), 3e-3, m=6)
    _, _, hard_exact = sm.risk_curve(8000, 40, seed=2, record=[39])
    _, _, hard_blind = sm.risk_curve(8000, 40, seed=2, record=[39], blind=True)
    assert hard_blind[0] > 1.5 * hard_exact[0]


@pytest.mark.slow
def test_adaptive_stopping_saves_about_a_fifth():
    """[RT] Thm 7 and Cor. 8: first-crossing stopping needs about 0.8 of the best fixed hold at eps = m^-3."""
    m = 8
    eps = m**-3.0
    prof = RecoveryProfile.exponential(0.5, 300.0)
    sm = StripModel(prof.flips(260), 0.0, m=m)
    nf = fixed_hold(sm, eps, 6000, 260, seed=3)
    st = sm.stopping(6000, 260, eps, seed=4)
    assert 0.74 < st["mean_reports"] / nf < 0.86
    assert st["error"] < 2 * eps


def test_v14_summaries():
    """[V14] Sec. V: Eq. 16 summary risks, Supp. Note 4 brute-force values, Eq. 11 distance and rank."""
    r = S.summary_risks(10, 9, 0.005)  # [V14] Eq. 16
    assert r["R_full"] == pytest.approx(3.87e-9, rel=2e-3)
    assert r["R_min"] == pytest.approx(2.68e-5, rel=2e-3)
    b = S.minimum_rank_risk(2, 5, 0.05)  # V14 Supp. Note 4
    assert b["R_full"] == pytest.approx(0.00231357, abs=1e-8)
    assert b["R_min_aligned"] == pytest.approx(0.00739842, abs=1e-8)
    assert S.max_distance(9, 8) == 9 and S.min_rank(9) == 8  # [V14] Eq. 11


def test_theorem5_certificate_for_v14_impact():
    """[RT] Thm 5 robustness ball for [V14]'s d = 9 impact 79 (l = 0.0009970, u = 0.0003401): radius 0.0065."""
    l, u = 0.0009970, 0.0003401
    assert C.separation_margin(l, u) == pytest.approx(0.013138, abs=1e-6)
    assert C.certify(l, u, 0.0065, 0.0065)["separated"]
    assert not C.certify(l, u, 0.0066, 0.0066)["separated"]
    assert C.kernel_budget([(0.1, 0.1)] * 3) == pytest.approx(0.0, abs=1e-6)


def test_protection_bounds():
    """[RT] Thm 6: unprotected-track count b, and the LP lower bound against exhaustive search."""
    assert P.isolated_frontier(10, 1e-3, 0.0) == 0
    assert P.required_unprotected(0.01, 0.001) == math.floor(math.log(0.98) / math.log(0.998))
    menu = {
        "z1": [P.Option(frozenset({1, 2, 3}), 1)],
        "z2": [P.Option(frozenset({3, 4, 5}), 1), P.Option(frozenset({6, 7}), 0)],
        "z3": [P.Option(frozenset({1, 5, 8}), 1)],
    }
    lb = P.lp_lower_bound(menu)["bound"]
    k, _ = P.exact_minimum(menu)
    assert lb <= k and k == 3


def test_parity_risk_edge_cases():
    """[V14] Eq. 5 at its edges: a fully random track, perfect tracks, a single track."""
    assert parity_risk([0.5, 0.1]) == 0.5
    assert parity_risk([0.0, 0.0]) == 0.0
    assert parity_risk([0.1]) == pytest.approx(0.1)


def test_floor_track_check_and_separation():
    """[RT] Sec. 9 failure mode 1 (track check on a circuit's own detectors), [V14] Sec. IV.C confidence
    construction (Clopper-Pearson upper limit 0.0003401 for 1 failure in 16,384; capped Hoeffding floor)."""
    stim = pytest.importorskip("stim")
    from breakwater_qec.theory import floor as F

    # one qubit measured 4 times: detectors compare consecutive reports, the observable is the first report
    c = stim.Circuit(
        """
        R 0
        M 0
        M 0
        DETECTOR rec[-1] rec[-2]
        M 0
        DETECTOR rec[-1] rec[-2]
        M 0
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-4]
        """
    )
    meas = F.measurements_by_qubit(c)[0]
    assert F.complement_check(c, [meas], 0)[0]["is_track"]
    assert not F.complement_check(c, [meas[:2]], 0)[0]["is_track"]
    # regression: a measurement included twice in the observable cancels, so the observable is constant
    # and no set of reports can be a track for it
    twice = stim.Circuit("R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert F.measurement_maps(twice)[1] == {0: set()}
    assert not F.complement_check(twice, [[0]], 0)[0]["is_track"]
    sep = F.separation(0.0009970, 1, 16384)
    assert sep["held_upper"] == pytest.approx(0.0003401, abs=2e-7)
    assert sep["ratio_lower"] > 2.93
    fl = F.conditional_floor([[[0.3, 0.2], [0.1, 0.4]]] * 50, cap=0.5, h=5.0)
    assert fl["lower_limit"] < fl["capped_mean"] <= fl["mean"]
