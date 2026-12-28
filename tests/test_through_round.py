"""Bursts whose errors arrive during a round, not only at its start (`Burst.through_round`)."""

from dataclasses import replace

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.burst_reweight import BurstModel  # noqa: E402
from breakwater_qec.impacts import ImpactDistribution, sample_impacts  # noqa: E402
from breakwater_qec.stim_burst import (  # noqa: E402
    RELAX_MODELS,
    SEARCH_THROUGH_ROUND,
    Burst,
    add_burst,
    for_search,
    layer_share,
    round_layers,
    round_plan,
    split_channel,
)

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
BURST = Burst(x=3, y=3, onset=1, length=3, tau=5, p_depol=0.1, p_phase=0.03, p_meas=0.02)


def surface(d=3, rounds=5):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=rounds, **NOISE)


def firing(circuit):
    """Each detector's firing probability, from Stim's own error model."""
    logs = np.zeros(circuit.num_detectors)
    for inst in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
        if inst.type == "error":
            for k in {t.val for t in inst.targets_copy() if t.is_relative_detector_id()}:
                logs[k] += np.log1p(-2 * inst.args_copy()[0])
    return (1 - np.exp(logs)) / 2


@pytest.mark.parametrize("relax_model", RELAX_MODELS)
@pytest.mark.parametrize("share", [0.0, 0.4, 1.0])
def test_decoder_model_matches_the_simulated_circuit(relax_model, share):
    c = surface()
    b = replace(BURST, relax_model=relax_model, through_round=share)
    np.testing.assert_allclose(BurstModel(c).detector_probabilities(b), firing(add_burst(c, b)), atol=1e-7)


def test_unset_simulates_as_before():
    c = surface()
    assert add_burst(c, BURST) == add_burst(c, replace(BURST, through_round=0.0))
    assert add_burst(c, BURST) != add_burst(c, replace(BURST, through_round=0.5))


def test_a_round_has_a_start_and_six_inner_layers():
    _, flat, starts, _ = round_plan(surface())
    inner, layers = round_layers(flat, starts)
    assert [layers[r] for r in range(5)] == [7] * 5
    assert sorted(inner.values()) == [r for r in range(5) for _ in range(6)]
    assert all(flat[i].name == "TICK" for i in inner)


def test_the_layers_make_up_the_whole_round():
    for s in (0.0, 0.3, 1.0):
        b = replace(BURST, through_round=s)
        assert layer_share(b, 7, True) + 6 * layer_share(b, 7, False) == pytest.approx(1)
    p = split_channel(0.1, 1 / 7, 0.75)
    assert 0.75 * (1 - (1 - 4 * p / 3) ** 7) == pytest.approx(0.1)


def test_per_shot_impacts_match():
    c = surface()
    b = replace(BURST, through_round=1.0)
    n = 40_000
    got = sample_impacts(c, b, n, ImpactDistribution(positions=[(3, 3)], onset=1), seed=3).detectors.mean(0)
    want = firing(add_burst(c, b))
    assert (np.abs(got - want) < 4.5 * np.sqrt(want * (1 - want) / n)).all()


def test_searching_decoders_assume_half_unless_told():
    c = surface()
    assert for_search(BURST).through_round == SEARCH_THROUGH_ROUND == 0.5
    assert bw.BurstAwareDecoder(c).template.through_round == 0.5
    assert bw.BurstAwareDecoder(c, burst=BURST).template.through_round == 0.5
    assert bw.BurstAwareDecoder(c, burst=replace(BURST, through_round=0.0)).template.through_round == 0.0
    assert bw.BurstAwareDecoder(c, preset="sycamore_2022", through_round=1.0).template.through_round == 1.0


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan"), "half"])
def test_out_of_range_is_refused(bad):
    with pytest.raises(ValueError, match="through_round"):
        replace(BURST, through_round=bad)


def test_bursts_spread_through_the_round_are_still_a_gain():
    """The case where decoding with every error at the round's start did worse than plain matching."""
    c = surface(5, 15)
    b = Burst(x=5, y=5, onset=0, length=2.5, tau=7.5, p_depol=0.1, through_round=1.0)
    shots, obs = add_burst(c, b).compile_detector_sampler(seed=5).sample(60_000, separate_observables=True)
    fails = {}
    for share in (0.0, 0.5):
        dec = bw.BurstAwareDecoder(c, burst=replace(b, through_round=share), quiet_switch_rate=0.01)
        fails[share] = int((dec.decode_batch(shots) != obs).sum())
        fails["blind"] = int((dec.quiet.decode_batch(shots).reshape(obs.shape) != obs).sum())
    assert fails[0.5] < 0.95 * fails["blind"] and fails[0.5] < 0.95 * fails[0.0]
