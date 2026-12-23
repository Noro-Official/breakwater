import pickle

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec import sinter_decoders as sd  # noqa: E402
from breakwater_qec.burst_decode import BurstAwareDecoder  # noqa: E402
from breakwater_qec.stim_burst import Burst, add_burst  # noqa: E402

TEMPLATE = Burst(x=0, y=0, onset=0, length=2.0, tau=6, p_depol=0.06)
BURST = Burst(x=2, y=2, onset=3, length=2.0, tau=6, p_depol=0.06)


def _circuit(d=3, rounds=12):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def _sinter_collect_works() -> bool:
    import sinter

    try:
        sinter.collect(
            tasks=[sinter.Task(circuit=_circuit(rounds=2))],
            decoders=["pymatching"],
            num_workers=1,
            max_shots=10,
        )
    except Exception:  # sinter 1.15 fails on NumPy >= 2.4 (count_nonzero returns a NumPy integer)
        return False
    return True


def test_compiled_matches_burst_aware_decoder():
    c = _circuit()
    dec = sd.BurstAwareSinterDecoder(TEMPLATE, [c], seed=1)
    comp = dec.compile_decoder_for_dem(dem=sd.quiet_dem(c))
    det, _ = add_burst(c, BURST).compile_detector_sampler(seed=5).sample(500, separate_observables=True)
    packed = np.packbits(det, axis=1, bitorder="little")
    out = comp.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
    assert out.dtype == np.uint8 and out.shape == (500, 1)
    ref = BurstAwareDecoder(c, TEMPLATE, seed=1, correlated=True).decode_batch(det.astype(np.uint8))
    assert np.array_equal(np.unpackbits(out, axis=1, bitorder="little")[:, :1], ref)


def test_picklable_and_rebuilt_per_process():
    c = _circuit()
    dec = sd.BurstAwareSinterDecoder(TEMPLATE, [c])
    dec.build(0)
    back = pickle.loads(pickle.dumps(dec))
    assert back._built == {} and back._texts == dec._texts


def test_picks_circuit_by_quiet_model():
    a, b = _circuit(rounds=6), _circuit(rounds=8)
    dec = sd.BurstAwareSinterDecoder(TEMPLATE, [a, b])
    assert dec._index(sd.quiet_dem(b)) == 1
    assert dec._index(sd.quiet_dem(a)) == 0
    with pytest.raises(ValueError, match="burst-free model"):
        dec._index(add_burst(a, BURST).detector_error_model(decompose_errors=True))
    with pytest.raises(ValueError):
        sd.BurstAwareSinterDecoder(TEMPLATE, [])


def test_sinter_collect_end_to_end():
    sinter = pytest.importorskip("sinter")
    if not _sinter_collect_works():
        pytest.skip("this sinter cannot run collect with this NumPy; use sinter >= 1.16")
    from breakwater_qec.stim_burst import sinter_tasks

    c = _circuit()
    tasks = sinter_tasks(c, [BURST], decoders=("D0", "E", "F"))
    assert [t.json_metadata["decoder"] for t in tasks] == ["D0", "E", "F"]
    assert tasks[1].decoder == sd.NAME
    stats = sinter.collect(
        tasks=tasks,
        decoders=["pymatching"],
        custom_decoders=sd.decoders(TEMPLATE, [c]),
        num_workers=2,
        max_shots=3000,
    )
    rate = {s.json_metadata["decoder"]: s.errors / s.shots for s in stats}
    assert set(rate) == {"D0", "E", "F"}
    assert all(s.shots == 3000 for s in stats)
    assert rate["E"] < 0.2
