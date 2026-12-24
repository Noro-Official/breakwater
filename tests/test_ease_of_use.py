"""The first things a new user tries should work, or say what to do instead."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec import cli  # noqa: E402
from breakwater_qec.burst_decode import alarm_threshold  # noqa: E402

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)


def memory(task="surface_code:rotated_memory_x", d=5, rounds=12, **noise):
    return stim.Circuit.generated(task, distance=d, rounds=rounds, **(noise or NOISE))


def fails(dec, det, obs):
    return int((np.asarray(dec.decode_batch(det)) != obs).any(1).sum())


@pytest.mark.parametrize(
    "burst",
    [
        dict(length=2.5, tau=6, p_depol=0.12),
        dict(length=5, tau=6, p_depol=0.12),
        dict(length=6, tau=200, p_depol=0.04),
    ],
    ids=["small", "wide", "long"],
)
def test_no_settings_helps_for_very_different_bursts(burst):
    c = memory()
    dec = bw.BurstAwareDecoder(c)
    s = bw.add_bursts(c, burst=bw.Burst(x=4, y=5, onset=1, **burst)).compile_detector_sampler(seed=1)
    det, obs = s.sample(30_000, separate_observables=True)
    assert fails(dec, det, obs) < 0.9 * fails(dec.quiet, det, obs)


def test_no_settings_leaves_ordinary_shots_alone():
    c = memory()
    det, obs = c.compile_detector_sampler(seed=2).sample(200_000, separate_observables=True)
    dec = bw.BurstAwareDecoder(c)
    a, b = fails(dec, det, obs), fails(dec.quiet, det, obs)
    assert (dec.last_choice >= 0).mean() < 5e-4
    assert a <= b + 6


def test_threshold_extrapolates_a_known_tail():
    x = np.random.default_rng(0).exponential(2.0, 100_000)
    for rate in (0.02, 1e-4, 1e-6):
        assert alarm_threshold(x, rate) == pytest.approx(-2 * np.log(rate), rel=0.1)
    with pytest.raises(ValueError):
        alarm_threshold(x, 0)


def test_circuit_file_error_model_and_foreign_objects(tmp_path):
    c = memory(d=3, rounds=6)
    c.to_file(tmp_path / "c.stim")
    c.detector_error_model(decompose_errors=True).to_file(tmp_path / "c.dem")

    # Deltakit's circuits convert with as_stim_circuit(), to the classes of its own fork of Stim.
    Fork = type("Circuit", (), {"__module__": "deltakit_stim._stim", "__str__": lambda self: str(c)})

    class Foreign:
        def as_stim_circuit(self):
            return Fork()

    det = c.compile_detector_sampler(seed=1).sample(200)
    want = bw.BurstAwareDecoder(c, seed=3).decode_batch(det)
    for src in (tmp_path / "c.stim", str(tmp_path / "c.stim"), Foreign(), Fork()):
        assert (bw.BurstAwareDecoder(src, seed=3).decode_batch(det) == want).all()
    assert bw.BurstAwareDecoder(tmp_path / "c.dem").decode_batch(det).shape == want.shape
    with pytest.raises(FileNotFoundError):
        bw.BurstAwareDecoder("missing.stim")
    with pytest.raises(TypeError, match="got int"):
        bw.BurstAwareDecoder(3)


def test_short_preset_names_and_a_default_strength():
    c = memory(d=3, rounds=6)
    assert "willow_repetition_2024_fit" in repr(bw.BurstAwareDecoder(c, preset="willow"))
    assert bw.add_bursts(c, preset="Sycamore") == bw.add_bursts(c, preset="sycamore_2022")
    with pytest.raises(KeyError, match="Did you mean 'willow'"):
        bw.BurstAwareDecoder(c, preset="wilow")
    with pytest.raises(ValueError, match="p_depol"):  # a simulation must be told how strong
        bw.add_bursts(c, preset="willow")
    assert "sycamore_2022" in bw.presets()


def test_mistakes_get_an_answer():
    c = memory(d=3, rounds=6)
    dec = bw.BurstAwareDecoder(c)
    det = c.compile_detector_sampler(seed=1).sample(10)
    with pytest.raises(ValueError, match="bit_packed_shots"):
        dec.decode_batch(np.packbits(det, axis=1, bitorder="little"))
    with pytest.raises(TypeError, match="preset= or burst="):
        bw.BurstAwareDecoder(c, p_depol=0.1)
    with pytest.raises(ValueError, match="no noise"):
        bw.BurstAwareDecoder(stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3))
    assert "candidate bursts" in repr(dec) and "matching" in repr(dec)


def test_color_codes_pick_a_decoder_that_works(monkeypatch):
    c = memory("color_code:memory_xyz", d=3, rounds=4)
    import importlib.util as iu

    real = iu.find_spec
    monkeypatch.setattr(
        iu, "find_spec", lambda n, *a: None if n in ("tesseract_decoder", "ldpc") else real(n, *a)
    )
    with pytest.raises(ImportError, match="breakwater-qec\\[tesseract\\]"):
        bw.BurstAwareDecoder(c)
    monkeypatch.undo()
    pytest.importorskip("ldpc")
    assert bw.BurstAwareDecoder(c).engine in ("tesseract", "bposd")


def test_sinter_needs_no_setup():
    sinter = pytest.importorskip("sinter")
    from importlib.metadata import version

    dec = bw.sinter_decoders.decoders()["breakwater-burst-aware"]
    c = memory(d=3, rounds=6)
    dem = c.detector_error_model(decompose_errors=True)
    det = c.compile_detector_sampler(seed=1).sample(50, bit_packed=True)
    out = dec.compile_decoder_for_dem(dem=dem).decode_shots_bit_packed(bit_packed_detection_event_data=det)
    assert out.shape == (50, 1)
    if tuple(map(int, version("sinter").split(".")[:2])) < (1, 16):
        pytest.skip("sinter 1.15's collect fails on NumPy 2.4")
    stats = sinter.collect(
        num_workers=1,
        tasks=[sinter.Task(circuit=c)],
        decoders=["breakwater-burst-aware"],
        custom_decoders=bw.sinter_decoders.decoders(),
        max_shots=500,
    )
    assert stats[0].shots == 500


def test_evaluate_finds_a_gain_and_admits_when_there_is_none(tmp_path, capsys):
    c = memory(rounds=15)
    e = bw.evaluate(c, shots=9000)
    assert e.helped and "times fewer failures" in str(e) and [r["burst"] for r in e.rows][-1] == "no burst"
    none = bw.evaluate(c, burst=bw.Burst(x=0, y=0, length=1, tau=1, p_depol=1e-4), shots=900)
    assert not none.helped and "No gain" in str(none) or "Too few" in str(none)
    c.to_file(tmp_path / "c.stim")
    assert cli.main(["evaluate", str(tmp_path / "c.stim"), "--shots", "900"]) == 0
    assert "BurstAwareDecoder(circuit)" in capsys.readouterr().out
    assert cli.main(["evaluate", "missing.stim"]) == 2
    with pytest.raises(TypeError, match="needs the circuit"):
        bw.evaluate(c.detector_error_model(decompose_errors=True))
