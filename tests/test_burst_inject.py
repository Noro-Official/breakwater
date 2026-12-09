import numpy as np
import pytest

stim = pytest.importorskip("stim")

from breakwater_qec.burst_fit import BurstFinder, DetectorGrid, FitConfig, inject_stream  # noqa: E402
from breakwater_qec.stim_burst import Burst  # noqa: E402


def _coords(c):
    """Generated repetition codes have detector coordinates but no QUBIT_COORDS; bursts need both."""
    return stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(c.num_qubits))) + c


def _circuits():
    kw = dict(distance=15, rounds=50)
    noisy = stim.Circuit.generated(
        "repetition_code:memory",
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
        **kw,
    )
    ideal = stim.Circuit.generated("repetition_code:memory", **kw)
    return _coords(noisy), _coords(ideal)


def test_injection_adds_only_burst_flips_and_is_found():
    noisy, ideal = _circuits()
    g = DetectorGrid.from_circuit(noisy)
    R = g.rounds
    real = noisy.compile_detector_sampler(seed=1).sample(3000)
    none = list(inject_stream([real[:1000], real[1000:]], ideal, [], seed=0))
    assert np.array_equal(np.vstack(none), real)
    onset = 1500 * R + 7
    b = Burst(
        x=float(g.xy[len(g.xy) // 2, 0]),
        y=float(g.xy[len(g.xy) // 2, 1]),
        onset=onset,
        length=4.0,
        tau=60.0,
        p_depol=0.3,
    )
    inj = np.vstack(list(inject_stream([real[:1000], real[1000:2000], real[2000:]], ideal, [b], seed=2)))
    diff = (inj != real).any(1)
    assert diff[:1499].sum() == 0 and diff[1500:1512].any()
    cfg = FitConfig(
        window=10, persist=3, neighbourhood=5.0, detector_cap=3.0, z_threshold=4.5, calibration_shots=500
    )
    f = BurstFinder(g, cfg)
    for a in range(0, len(inj), 500):
        f.feed(inj[a : a + 500])
    ev = f.finish()
    assert any(abs(e.start - onset) < 200 for e in ev)
