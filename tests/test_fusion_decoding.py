from types import SimpleNamespace

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pymatching = pytest.importorskip("pymatching")
fb = pytest.importorskip("fusion_blossom")

import scipy.sparse as sp  # noqa: E402

import breakwater_qec as bw  # noqa: E402
from breakwater_qec.burst_decode import BurstAwareDecoder  # noqa: E402
from breakwater_qec.fusion_decoding import FusionBurstAware, FusionBurstMatching  # noqa: E402
from breakwater_qec.information import InformationSet, decoder  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402

TEMPLATE = Burst(x=0, y=0, onset=0, length=2.0, tau=6.0, p_depol=0.1)


def _surface(d=3, rounds=6):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def _pm_weight(m, row):
    total = 0.0
    for a, b in m.decode_to_edges_array(row):
        a, b = int(a), int(b)
        total += m.get_boundary_edge_data(a)["weight"] if b == -1 else m.get_edge_data(a, b)["weight"]
    return total


def test_dynamic_weights_reset_after_each_shot():
    # path 0-1-2-3 with virtual ends: defects 1, 2 match through the middle edge unless it is made heavy
    s = fb.SolverSerial(fb.SolverInitializer(4, [(0, 1, 100), (1, 2, 100), (2, 3, 100)], [0, 3]))
    s.solve(fb.SyndromePattern(defect_vertices=[1, 2], dynamic_weights=[(1, 1000)]))
    assert sorted(s.subgraph()) == [0, 2]
    s.clear()
    s.solve(fb.SyndromePattern([1, 2]))
    assert s.subgraph() == [1]


def test_trigger_matches_pymatching_on_burst_shots():
    c = _surface()
    model = bw.drop_in.burst_model(c)
    f = FusionBurstMatching(model)
    burst = Burst(x=2, y=2, onset=1, length=2.0, tau=6.0, p_depol=0.1)
    det, obs = add_burst(c, burst).compile_detector_sampler(seed=3).sample(400, separate_observables=True)
    pm = model.matching(burst)
    w = f.weights(burst)
    assert 0 < len(w.dynamic) <= f.n_pairs
    fw = f.float_weights(burst)
    H = model.edges.H.tocsc()
    for row in det[:100]:
        cols = f.solve_edges(np.flatnonzero(row), w)
        syn = np.zeros(model.num_detectors, np.uint8)
        for j in cols:
            syn[H.indices[H.indptr[j] : H.indptr[j + 1]]] ^= 1
        assert (syn == row).all()  # the correction explains the syndrome
        # both are exact minimum-weight matchings of the same graph
        assert fw[cols].sum() == pytest.approx(_pm_weight(pm, row), abs=0.05)
    pf, pp = f.decode_batch(det, burst), pm.decode_batch(det)
    assert pf.shape == pp.shape
    assert abs(int((pf != obs).any(1).sum()) - int((pp != obs).any(1).sum())) <= 2


def test_quiet_weights_send_nothing():
    f = FusionBurstMatching(bw.drop_in.burst_model(_surface()))
    assert f.weights(None).dynamic == []


def test_parallel_edges_keep_the_lightest_and_its_observable():
    # two edges join detector 0 to the boundary, one flips the observable; the lighter one must be reported
    H = sp.csc_matrix(np.array([[1, 1, 1], [0, 0, 1]], np.uint8))
    O = sp.csc_matrix(np.array([[0, 1, 0]], np.uint8))
    probs = {"quiet": np.array([0.2, 0.01, 0.01]), "burst": np.array([0.01, 0.3, 0.01])}
    model = SimpleNamespace(
        edges=SimpleNamespace(H=H, O=O),
        num_detectors=2,
        num_observables=1,
        edge_probabilities=lambda b: probs["quiet" if b is None else "burst"],
    )
    f = FusionBurstMatching(model)
    assert f.n_pairs == 2
    assert f.decode(np.array([1, 0], np.uint8)).tolist() == [0]  # quiet: column 0, no flip
    assert f.decode(np.array([1, 0], np.uint8), burst="b").tolist() == [1]  # burst: column 1 is lighter


def test_no_trigger_picks_the_same_burst_as_pymatching_path():
    c = _surface()
    dec = BurstAwareDecoder(c, TEMPLATE, calibration_shots=2000, seed=2)
    fe = FusionBurstAware(dec)
    burst = Burst(x=2, y=2, onset=0, length=2.0, tau=6.0, p_depol=0.1)
    det, obs = add_burst(c, burst).compile_detector_sampler(seed=5).sample(300, separate_observables=True)
    pp, pf = dec.decode_batch(det), fe.decode_batch(det)
    assert (dec.last_choice == fe.last_choice).all()
    assert (dec.last_choice >= 0).any()
    assert abs(int((pf != obs).any(1).sum()) - int((pp != obs).any(1).sum())) <= 2


def test_rebuild_decoder_rejected():
    c = _surface(rounds=3)
    from breakwater_qec.burst_decode import Candidate

    dec = BurstAwareDecoder(c, TEMPLATE, method="rebuild", candidates=[Candidate(2, 2, 0)], threshold=0.0)
    with pytest.raises(ValueError, match="reweight"):
        FusionBurstAware(dec)


def test_registered_as_deployable():
    spec = decoder("E_fusion")
    assert spec.information is InformationSet.ESTIMATED_EVENT and spec.deployable


def test_single_edge_fast_path_matches_general_merge():
    # surface-code graphs have one edge per detector pair, so weights skip the parallel-edge merge; the
    # result must be what the general merge gives
    circuit = _surface()
    model = bw.drop_in.burst_model(circuit)
    fast = FusionBurstMatching(model)
    assert fast._one_per_pair
    general = FusionBurstMatching(model)
    general._one_per_pair = False
    burst = Burst(x=2, y=2, onset=1, length=2.0, tau=6.0, p_depol=0.1)
    a, b = fast.weights(burst), general.weights(burst)
    assert len(a.dynamic) > 0
    assert a.dynamic == b.dynamic
    assert np.array_equal(a.chosen, b.chosen)
