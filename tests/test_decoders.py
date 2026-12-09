import numpy as np
import pytest

from breakwater_qec import decoders


class _FakeDem:
    num_observables = 2


class _Echo:
    """Predicts the first two detection bits as the observables."""

    def decode_batch(self, det):
        return np.asarray(det)[:, :2]


class _SinterStyle:
    def compile_decoder_for_dem(self, dem):
        class C:
            def decode_shots_bit_packed(self, bit_packed_detection_event_data):
                det = np.unpackbits(bit_packed_detection_event_data, axis=1, bitorder="little")
                return np.packbits(det[:, :2], axis=1, bitorder="little")

        return C()


def test_factory_and_sinter_adapters_agree():
    det = np.random.default_rng(0).random((50, 13)) < 0.3
    f = decoders._wrap(lambda dem: _Echo(), _FakeDem())
    s = decoders._wrap(_SinterStyle(), _FakeDem())
    assert np.array_equal(f.decode(det), det[:, :2]) and np.array_equal(s.decode(det), det[:, :2])
    with pytest.raises(TypeError):
        decoders._wrap(42, _FakeDem())
    with pytest.raises(TypeError, match="decode_batch"):
        decoders._wrap(lambda dem: object(), _FakeDem())


def test_resolve_labels_what_a_decoder_sees():
    assert decoders.resolve("D0", "D0").deployable and not decoders.resolve("F", "F").deployable
    assert decoders.resolve("E", "E").sees == "syndrome"
    d = decoders.resolve("mine", {"import": "numpy:zeros", "sees": "burst"})
    assert not d.deployable and d.spec["import"] == "numpy:zeros"
    with pytest.raises(ValueError, match="sees"):
        decoders.resolve("x", {"import": "numpy:zeros", "sees": "everything"})
    with pytest.raises(ValueError, match="unknown built-in"):
        decoders.resolve("x", "Z9")
    with pytest.raises(ValueError, match="module:attr"):
        decoders._import("numpy.zeros")
    assert decoders.from_object(_SinterStyle(), "s").spec["sees"] == "quiet"


def test_compare_decoders_with_plugins():
    stim = pytest.importorskip("stim")
    pymatching = pytest.importorskip("pymatching")
    import breakwater_qec as bw

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=10,
        after_clifford_depolarization=2e-3,
        before_measure_flip_probability=2e-3,
    )
    noise = bw.NoiseModel.custom(decay_time_s=6e-6, footprint_mm=1.5, rate_per_s=0.1, p_depol=0.15)
    r = bw.compare_decoders(
        bw.Device.from_stim(c),
        noise,
        cycle_time_us=1.0,
        pitch_mm=1.15,
        shots=600,
        decoders={
            "as_factory": pymatching.Matching.from_detector_error_model,
            "as_import": {"import": "pymatching:Matching.from_detector_error_model"},
        },
    )
    rows = {row["decoder"]: row for row in r.rows}
    assert rows["as_factory"]["failure"] == rows["D0"]["failure"] == rows["as_import"]["failure"]
    assert rows["as_import"]["gap_closed"] in (0.0, None) and rows["F"]["deployable"] is False
    assert any("cannot be re-run" in n for n in r.notes)
    bf = bw.burst_failure(
        bw.Device.from_stim(c),
        noise,
        cycle_time_us=1.0,
        pitch_mm=1.15,
        shots=300,
        decoder={"import": "pymatching:Matching.from_detector_error_model"},
    )
    plain = bw.burst_failure(bw.Device.from_stim(c), noise, cycle_time_us=1.0, pitch_mm=1.15, shots=300)
    assert bf.rows[0]["D0"] == plain.rows[0]["D0"]
