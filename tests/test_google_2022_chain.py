"""The test on Google's 2022 repetition-code shots: its rules and arithmetic, on simulated shots."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")
FOLDER = Path(__file__).resolve().parents[1] / "benchmarks" / "google_2022_chain"


@pytest.fixture(scope="module")
def study():
    spec = importlib.util.spec_from_file_location("google_2022_chain", FOLDER / "chain.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def shots(study):
    """Shots of the distance-25 chain with one observable per data qubit, so that every flip is known."""
    c = study.folded_chain(1.3)
    each = stim.Circuit()
    for inst in c.flattened():
        if inst.name != "OBSERVABLE_INCLUDE":
            each.append(inst)
    for k in range(25):
        each.append("OBSERVABLE_INCLUDE", [stim.target_rec(k - 25)], k)
    det, flips = each.compile_detector_sampler(seed=1).sample(20_000, separate_observables=True)
    return study.Chain(c), det, flips


def test_every_data_qubit_is_recovered_from_the_last_one(shots):
    chain, det, flips = shots
    assert chain.distance == 25
    for q in range(25):
        assert (chain.flips(det, flips[:, 24], q) == flips[:, q]).all()


@pytest.mark.parametrize("start", [0, 8, 20])
def test_a_cut_decodes_as_well_as_a_chain_of_its_own(shots, start):
    chain, det, flips = shots
    got = chain.matcher(None, start, 5).decode_batch(det[:, chain.cut(start, 5)]).reshape(-1)
    cut = (got != flips[:, start + 4]).mean()
    own = stim.Circuit.generated(
        "repetition_code:memory", distance=5, rounds=50, after_clifford_depolarization=0.0078,
        before_measure_flip_probability=0.0234, before_round_data_depolarization=0.0117,
    )  # fmt: skip
    import pymatching

    m = pymatching.Matching.from_detector_error_model(
        own.detector_error_model(decompose_errors=True), enable_correlations=True
    )
    x, o = own.compile_detector_sampler(seed=2).sample(20_000, separate_observables=True)
    alone = (m.decode_batch(x) != o).mean()
    assert 0.005 < alone < 0.05
    assert abs(cut - alone) < 5 * np.sqrt(2 * alone / 20_000)


def test_the_whole_chain_matches_stims_own_model(study, shots):
    import pymatching

    chain, det, flips = shots
    dem = chain.circuit.detector_error_model(decompose_errors=True)
    m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    ours = chain.matcher(None, 0, 25).decode_batch(det[:2000]).reshape(-1)
    assert (ours == m.decode_batch(det[:2000]).reshape(-1)).mean() > 0.999


def test_sign_flip(study):
    assert study.sign_flip(np.zeros(9, int)) == 1.0
    assert study.sign_flip(np.array([1, -1, 1, -1])) == 1.0
    assert study.sign_flip(np.ones(10, int)) == pytest.approx(2 / 2**10, rel=0.4)


def test_calibration_leaves_out_a_burst_and_keeps_the_order(study):
    det = np.random.default_rng(1).random((10_000, 40)) < 0.05
    det[3000:3500] |= np.random.default_rng(2).random((500, 40)) < 0.2
    rows = study.ordinary(det, {"block_shots": 100, "blocks": 50})
    assert len(rows) == 5000 and (np.diff(rows) > 0).all()
    assert not ((rows >= 3000) & (rows < 3500)).any()


def test_no_shots_are_read_before_registration(study, tmp_path):
    rules = json.loads((FOLDER / "protocol.json").read_text())
    if rules["status"] == "registered":
        pytest.skip("registered")
    with pytest.raises(SystemExit, match="nothing was read"):
        study.run(tmp_path, tmp_path / "out")
