import json

import numpy as np
import pytest

from breakwater_qec import datasets


def _square(x):
    return x * x


def test_archive_discovery_prefers_noisy_and_finds_ideal(tmp_path):
    for basis in ("X", "Z"):
        for k in range(2):
            d = tmp_path / basis / f"sample_{k:02d}"
            d.mkdir(parents=True)
            (d / "circuit_noisy.stim").write_text("")
            (d / "circuit_ideal.stim").write_text("")
            (d / "detection_events.b8").write_bytes(b"")
            (d / "obs_flips_actual.b8").write_bytes(b"")
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "c.stim").write_text("")
    ex = datasets.archive(tmp_path)
    assert [e.name for e in ex] == ["X/sample_00", "X/sample_01", "Z/sample_00", "Z/sample_01"]
    assert ex[0].circuit.name == "circuit_noisy.stim" and ex[0].ideal.name == "circuit_ideal.stim"
    assert ex[0].basis == "X" and ex[3].basis == "Z" and ex[0].obs_actual is not None
    with pytest.raises(FileNotFoundError, match="no experiments"):
        datasets.archive(tmp_path / "empty")


def test_shot_formats_agree(tmp_path):
    rng = np.random.default_rng(0)
    det = rng.random((37, 13)) < 0.2
    (tmp_path / "e.01").write_text("\n".join("".join("1" if b else "0" for b in r) for r in det) + "\n")
    (tmp_path / "e.dets").write_text(
        "\n".join("shot " + " ".join(f"D{k}" for k in np.nonzero(r)[0]) for r in det) + "\n"
    )
    packed = np.packbits(det, axis=1, bitorder="little")
    (tmp_path / "e.b8").write_bytes(packed.tobytes())
    for suf in (".01", ".dets", ".b8"):
        got = np.vstack(list(datasets.read_events(tmp_path / f"e{suf}", 13, chunk_shots=10)))
        assert np.array_equal(got, det), suf
        assert datasets.count_shots(tmp_path / f"e{suf}", 13) == 37
    with pytest.raises(ValueError, match="whole number"):
        list(datasets.read_events(tmp_path / "e.b8", 21))
    with pytest.raises(ValueError, match="unknown shot format"):
        datasets.read_events(tmp_path / "e.txt", 13)


def test_pmap_keeps_order_with_workers():
    assert datasets.pmap(_square, range(7), workers=2) == [x * x for x in range(7)]
    assert datasets.pmap(_square, [3], workers=4) == [9]


def test_cfg_key_tracks_settings():
    from breakwater_qec.burst_fit import FitConfig

    assert datasets.cfg_key(FitConfig()) == datasets.cfg_key(FitConfig())
    assert datasets.cfg_key(FitConfig(window=50)) != datasets.cfg_key(FitConfig())
    json.dumps(datasets.cfg_key(FitConfig()))


def test_diagnose_archive_end_to_end(tmp_path):
    stim = pytest.importorskip("stim")
    import breakwater_qec as bw

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=40,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    for basis in ("X", "Z"):
        for k in range(2):
            d = tmp_path / basis / f"sample_{k:02d}"
            d.mkdir(parents=True)
            c.to_file(str(d / "circuit_noisy.stim"))
            det = c.compile_detector_sampler(seed=10 * k + (basis == "Z")).sample(1500)
            stim.write_shot_data_file(
                data=det, path=str(d / "detection_events.b8"), format="b8", num_detectors=c.num_detectors
            )
    kw = dict(
        root=str(tmp_path),
        cycle_time_us=1.0,
        window=10,
        threshold_rounds=5e4,
        null_shots=500,
        checkpoint=str(tmp_path / "ck"),
    )
    r = bw.diagnose_archive(**kw, workers=2)
    assert r.summary["experiments"] == 4 and r.summary["events"] == 0 and r.summary["resumed"] == 0
    again = bw.diagnose_archive(**kw)
    assert (
        again.summary["resumed"] == 4
        and again.payload()["summary"]["rounds"] == r.payload()["summary"]["rounds"]
    )
    with pytest.raises(bw.SpecError, match="no experiments"):
        bw.diagnose_archive(root=str(tmp_path), cycle_time_us=1.0, include=["W/"])


def test_workers_give_the_same_numbers_and_streaming_benchmark_runs(tmp_path):
    stim = pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    import breakwater_qec as bw

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=10,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    noise = bw.NoiseModel.custom(decay_time_s=5e-6, footprint_mm=1.5, rate_per_s=0.1, p_depol=0.15)
    one = bw.burst_failure(
        bw.Device.from_stim(c), noise, cycle_time_us=1.0, pitch_mm=1.15, shots=300, positions="grid"
    )
    two = bw.burst_failure(
        bw.Device.from_stim(c),
        noise,
        cycle_time_us=1.0,
        pitch_mm=1.15,
        shots=300,
        positions="grid",
        workers=2,
    )
    assert one.rows == two.rows
    rep = stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(29)))
    noisy = rep + stim.Circuit.generated(
        "repetition_code:memory",
        distance=15,
        rounds=50,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    ideal = rep + stim.Circuit.generated("repetition_code:memory", distance=15, rounds=50)
    noisy.to_file(str(tmp_path / "n.stim"))
    ideal.to_file(str(tmp_path / "i.stim"))
    det = noisy.compile_detector_sampler(seed=4).sample(1500)
    stim.write_shot_data_file(
        data=det, path=str(tmp_path / "d.b8"), format="b8", num_detectors=noisy.num_detectors
    )
    r = bw.streaming_benchmark(
        bw.Device.from_stim(tmp_path / "n.stim"),
        events=str(tmp_path / "d.b8"),
        ideal=str(tmp_path / "i.stim"),
        cycle_time_us=1.0,
        decay_time_s=40e-6,
        shots=600,
        injections=3,
        strength=0.4,
        footprint_qubits=10,
        window=10,
        threshold_rounds=5e4,
        null_shots=500,
    )
    s = r.summary
    from breakwater_qec.burst_fit import DetectorGrid

    assert s["rounds"] == 600 * DetectorGrid.from_circuit(noisy).rounds
    assert s["us_per_round_median"] > 0 and s["detected"] >= 2
    assert all(row["delay_rounds"] is None or row["delay_rounds"] >= 0 for row in r.rows)
