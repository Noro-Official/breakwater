import numpy as np
import pytest

from breakwater_qec.bootstrap import StratifiedEventBootstrap
from breakwater_qec.estimands import QuietBaseline, decoder_contrast
from breakwater_qec.events import EventBank
from breakwater_qec.records import IntegrityError, TaskTable


def _coupled(n_events=150, shots=64, pa=0.12, pb=0.09, seed=0):
    """Two decoders on the same shots: b fails only on shots a also fails (strong coupling)."""
    rng = np.random.default_rng(seed)
    bank = EventBank(stratum=np.zeros(n_events, int), pool_counts=np.array([1000]), sha256="x")
    t = TaskTable._empty(n_events)
    for e in range(n_events):
        for m in ("Z", "X"):
            a = rng.random(shots) < pa
            b = a & (rng.random(shots) < pb / pa)
            t._put(("lay", "D0", m), e, [int((~a).sum()), int(a.sum()), 0, 0])
            t._put(("lay", "F", m), e, [int((~b).sum()), int(b.sum()), 0, 0])
            t._put_joint(
                "lay",
                "D0",
                "F",
                m,
                e,
                [int((~a & ~b).sum()), int((a & ~b).sum()), int((~a & b).sum()), int((a & b).sum())],
            )
    q = QuietBaseline(point={(d, m): 0.0 for d in ("D0", "F") for m in ("Z", "X")}, draws={})
    return t, StratifiedEventBootstrap(bank, n_boot=1500, seed=11), q


def test_paired_keeps_point_estimates_and_narrows_coupled_intervals():
    t, boot, q = _coupled()
    p = decoder_contrast(t, boot, "lay", "D0", "F", q, within_event="paired")
    b = decoder_contrast(t, boot, "lay", "D0", "F", q, within_event="binomial")
    assert p.diff == b.diff
    assert (p.diff_ci[1] - p.diff_ci[0]) < 0.85 * (b.diff_ci[1] - b.diff_ci[0])
    assert p.diff_ci[0] < 0.03 < p.diff_ci[1] + 0.01


def test_joint_table_must_agree_with_histograms():
    t, _boot, _q = _coupled(n_events=3)
    t.joint.clear()
    with pytest.raises(IntegrityError, match="disagrees"):
        t._put_joint("lay", "D0", "F", "Z", 0, [60, 1, 1, 2])


def test_paired_needs_joint_tables():
    t, boot, q = _coupled(n_events=20)
    t.joint.clear()
    with pytest.raises(IntegrityError, match="no joint outcome table"):
        decoder_contrast(t, boot, "lay", "D0", "F", q)
