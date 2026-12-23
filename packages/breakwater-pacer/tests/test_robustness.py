"""Robustness verdicts: logic on synthetic cells, and the archived map's known features."""

import pytest
from breakwater_pacer.archive import find_archive
from breakwater_pacer.robustness import Cell, judge

from breakwater_qec.estimands import Contrast, Status
from breakwater_qec.information import decoder


def _cell(value, status):
    k = Contrast("a", "b", decoder("D0"), 0.0, 0.0, 0.0, [0, 0], 1.0, [1, 1], status)
    return Cell("axis", value, "a", k)


T, C, U = Status.B_LOWER, Status.A_LOWER, Status.UNRESOLVED


@pytest.mark.parametrize(
    "statuses, verdict, frontiers",
    [
        ([T, T, T], "typed robustly lower", []),
        ([C, C], "comparator robustly lower", []),
        ([T, U, T], "typed lower where resolved", []),
        ([U, C, U, T, T], "sign changes", [(1.0, 3.0)]),
        ([U, U], "unresolved everywhere", []),
    ],
)
def test_judge(statuses, verdict, frontiers):
    cells = [_cell(float(i), s) for i, s in enumerate(statuses)]
    assert judge(cells) == (verdict, frontiers)
    for c in cells:  # simultaneous intervals agreeing with the nominal ones give the same verdict
        c.simultaneous_ci = [1.0, 2.0] if c.sign == 1 else ([-2.0, -1.0] if c.sign == -1 else [-1.0, 1.0])
    assert judge(cells, simultaneous=True) == (verdict, frontiers)


def test_admissible_set_restricts_the_verdict():
    cells = [_cell(0.0, C), _cell(1.0, T), _cell(2.0, T)]
    assert judge(cells)[0] == "sign changes"
    assert judge(cells, admissible=(1.0, 2.0))[0] == "typed robustly lower"


ARCHIVE = find_archive()


@pytest.mark.skipif(ARCHIVE is None, reason="PACER archive checkout not found")
def test_five_round_reversal_depends_on_ignoring_shot_noise():
    """Fig. 5c's 0.60 (0.28-0.97) is resolved only when per-event failure fractions are treated as exact."""
    from breakwater_pacer.archive import load_cohort

    from breakwater_qec.bootstrap import StratifiedEventBootstrap
    from breakwater_qec.estimands import QuietBaseline, contrast

    co = load_cohort(ARCHIVE, "regime")
    boot = StratifiedEventBootstrap(co.bank)
    q = QuietBaseline.from_pacer_json(ARCHIVE / "quiet_d9.json", 9, ("D0", "F"))
    archived = contrast(co.table, boot, "dur5|shallow", "dur5|typed_paper", "D0", q, baseline_draws=False)
    with_shots = contrast(
        co.table,
        boot,
        "dur5|shallow",
        "dur5|typed_paper",
        "D0",
        q,
        baseline_draws=False,
        within_event="binomial",
    )
    assert round(archived.ratio, 2) == round(with_shots.ratio, 2) == 0.60
    assert archived.status is Status.A_LOWER and [round(x, 2) for x in archived.ratio_ci] == [0.28, 0.97]
    assert with_shots.status is Status.UNRESOLVED and with_shots.ratio_ci[1] > 1


@pytest.mark.skipif(ARCHIVE is None, reason="PACER archive checkout not found")
def test_archived_map_headlines():
    from breakwater_pacer import robustness

    verdicts, crit = robustness.build(ARCHIVE)
    v = {(x.axis, x.comparator, x.decoder): x for x in verdicts}
    assert crit > 2.5  # simultaneous intervals are wider than nominal ones
    d9 = next(c for c in v[("distance", "deep", "D0C")].cells if c.value == 9.0)
    assert round(d9.contrast.ratio, 2) == 1.62 and d9.sign_simultaneous == 1  # Fig. 2a survives everything
    assert not v[("distance", "deep", "F")].deployable
    assert not v[("footprint", "universal", "D0")].budget_matched
    assert ("protected_count", "shallow (168)", "D0C") in v


@pytest.mark.skipif(ARCHIVE is None, reason="PACER archive checkout not found")
def test_oracle_information_narrows_the_layout_gap_in_precision_cohorts():
    from breakwater_pacer import robustness

    rows = {(r.cohort, r.comparator, r.oracle): r for r in robustness.information_interactions(ARCHIVE)}
    for key in [
        ("d=9 precision", "deep", "FC"),
        ("d=9 precision", "shallow", "FC"),
        ("d=13 precision", "deep", "FC"),
        ("d=13 precision", "shallow", "FC"),
    ]:
        assert rows[key].status == "information narrows the gap"
    assert (
        rows[("d=13 precision", "deep", "FC")].gap_oracle[1]
        < 0
        < rows[("d=13 precision", "deep", "FC")].gap_oracle[2]
    )
