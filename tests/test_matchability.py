"""Matching must never be used, without saying so, on an error model it cannot represent."""

import pickle

import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.burst_decode import BurstAwareDecoder  # noqa: E402
from breakwater_qec.matchability import dropped_probability, matcher_for  # noqa: E402
from breakwater_qec.stim_burst import Burst, failure_rates, sinter_tasks  # noqa: E402

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
BURST = Burst(x=3, y=3, onset=1, length=2, tau=5, p_depol=0.05, p_phase=0.05, p_meas=0.02)


def gen(task, d=3):
    return stim.Circuit.generated(task, distance=d, rounds=2 * d, **NOISE)


@pytest.mark.parametrize("d", [3, 5])
def test_color_code_is_refused_by_every_entry_point(d):
    c = gen("color_code:memory_xyz", d)
    for call in (
        lambda: matcher_for(c),
        lambda: bw.burst_matching(c, burst=BURST),
        lambda: bw.burst_matching(c, burst=BURST, correlated=True),
        lambda: bw.BurstAwareMatching(c, burst=BURST),
        lambda: BurstAwareDecoder(c, BURST, method="rebuild"),
        lambda: failure_rates(c, BURST, shots=10),
    ):
        with pytest.raises(bw.UnmatchableModelError, match="silently ignore") as e:
            call()
        assert 0 < e.value.dropped < e.value.total


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "surface_code:unrotated_memory_z"])
def test_surface_codes_drop_nothing_with_or_without_a_burst(task):
    c = gen(task, 5)
    m = bw.drop_in.burst_model(c)
    assert m.unmatchable_probability(None)[0] == 0 and m.unmatchable_probability(BURST)[0] == 0
    bw.burst_matching(c, burst=BURST)


def test_opting_out_warns_or_stays_silent(recwarn):
    c = gen("color_code:memory_xyz")
    bw.burst_matching(c, burst=BURST, on_unmatchable="ignore")
    assert not [w for w in recwarn if w.category is RuntimeWarning]
    with pytest.warns(RuntimeWarning, match="total error probability"):
        bw.burst_matching(c, burst=BURST, on_unmatchable="warn")
    with pytest.raises(ValueError, match="on_unmatchable"):
        bw.burst_matching(c, burst=BURST, on_unmatchable="maybe")


def test_dropped_probability_counts_hyperedges_and_undetectable_parts():
    dem = stim.DetectorErrorModel(
        "error(0.1) D0 D1\nerror(0.2) D0 D1 D2\nerror(0.3) D0 ^ L0\nerror(0.05) D0 D1 ^ D2 L0"
    )
    dropped, total = dropped_probability(dem)
    assert dropped == pytest.approx(0.5) and total == pytest.approx(0.65)


def test_sinter_tasks_warn_because_the_decoder_is_chosen_later():
    pytest.importorskip("sinter")
    with pytest.warns(RuntimeWarning, match="matching cannot represent"):
        sinter_tasks(gen("color_code:memory_xyz"), [BURST])


def test_the_error_survives_a_worker_process():
    e = pickle.loads(pickle.dumps(bw.UnmatchableModelError("m", 0.1, 0.4)))
    assert (str(e), e.dropped, e.total) == ("m", 0.1, 0.4)
