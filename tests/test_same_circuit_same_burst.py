"""Rewriting a circuit without changing its meaning must not change the burst, and wrong input must not pass silently."""

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402

BURST = bw.Burst(x=5, y=5, onset=4, length=4, tau=100, p_depol=0.12, p_meas=0.05)


def memory(task="surface_code:rotated_memory_x", d=5, r=8, p=0.002):
    return stim.Circuit.generated(
        task,
        distance=d,
        rounds=r,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p,
    )


def detectors_last(circuit):
    """Every DETECTOR and OBSERVABLE_INCLUDE moved after the last gate, pointing at the same measurements."""
    flat = circuit.flattened()
    total, made, out, late = flat.num_measurements, 0, stim.Circuit(), []
    for inst in flat:
        if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            targets = [stim.target_rec(made + t.value - total) for t in inst.targets_copy()]
            late.append((inst.name, targets, inst.gate_args_copy()))
        else:
            out.append(inst)
            made += inst.num_measurements
    for line in late:
        out.append(*line)
    return out


def with_colour(circuit):
    """Detectors as Chromobius writes them: (x, y, t, colour)."""
    out = stim.Circuit()
    for k, inst in enumerate(circuit.flattened()):
        if inst.name == "DETECTOR":
            out.append(inst.name, inst.targets_copy(), [*inst.gate_args_copy(), k % 3])
        else:
            out.append(inst)
    return out


def errors(circuit):
    """The circuit's error model as {symptom: probability}."""
    out = {}
    for e in circuit.detector_error_model(decompose_errors=False).flattened():
        if e.type == "error":
            key = tuple(sorted(map(str, e.targets_copy())))
            p, q = out.get(key, 0.0), e.args_copy()[0]
            out[key] = p + q - 2 * p * q
    return out


def assert_same(a, b):
    a, b = errors(a), errors(b)
    assert a.keys() == b.keys()
    assert max(abs(a[k] - b[k]) for k in a) < 1e-9


@pytest.mark.parametrize("rewrite", [detectors_last, with_colour])
@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "surface_code:unrotated_memory_z"])
def test_the_burst_does_not_depend_on_how_detectors_are_written(rewrite, task):
    c = memory(task, d=3)
    same = rewrite(c)
    assert_same(c, same)
    burst = bw.Burst(x=2, y=2, onset=4, length=4, tau=100, p_depol=0.12, p_meas=0.05)
    noisy = bw.add_bursts(c, burst=burst)
    assert len(errors(noisy)) >= len(errors(c)) and max(errors(noisy).values()) > 5 * max(errors(c).values())
    assert_same(noisy, bw.add_bursts(same, burst=burst))
    model = bw.drop_in.burst_model
    assert model(same).rounds() == model(c).rounds()


def test_noise_of_strength_zero_does_not_move_the_burst():
    def rounds(idle):
        body = f"{idle}\nR 1 3\nCX 0 1 2 3\nCX 2 1 4 3\nM 1 3\nSHIFT_COORDS(0, 0, 1)\n"
        text = "".join(f"QUBIT_COORDS({q}, 0) {q}\n" for q in range(5)) + "R 0 1 2 3 4\n"
        text += body + "DETECTOR(1, 0, 0) rec[-2]\nDETECTOR(3, 0, 0) rec[-1]\n"
        for _ in range(5):
            text += body + "DETECTOR(1, 0, 0) rec[-2] rec[-4]\nDETECTOR(3, 0, 0) rec[-1] rec[-3]\n"
        return stim.Circuit(text + "M 0 2 4\nOBSERVABLE_INCLUDE(0) rec[-1]\n")

    burst = bw.Burst(x=2, y=0, onset=2, length=3, tau=50, p_depol=0.1)
    assert_same(
        bw.add_bursts(rounds(""), burst=burst), bw.add_bursts(rounds("DEPOLARIZE1(0) 0 2 4"), burst=burst)
    )


def test_unpacked_shots_are_not_read_as_packed():
    c = memory(d=3)
    decoder = bw.BurstAwareDecoder(c)
    shots = c.compile_detector_sampler(seed=1).sample(50)
    packed = np.packbits(shots, axis=1, bitorder="little")
    assert (decoder.decode_batch(packed, bit_packed_shots=True) == decoder.decode_batch(shots)).all()
    for wrong in (shots, shots.astype(np.uint8), packed[:, :-1]):
        with pytest.raises(ValueError, match="bytes per shot"):
            decoder.decode_batch(wrong, bit_packed_shots=True)


def test_one_circuit_is_checked_against_the_task_too():
    from breakwater_qec.sinter_decoders import BurstAwareSinterDecoder, quiet_dem

    x, z = memory(d=3), memory("surface_code:rotated_memory_z", d=3)
    decoder = BurstAwareSinterDecoder(BURST, [x])
    decoder.compile_decoder_for_dem(dem=quiet_dem(x))
    for other in (z, memory(d=3, p=0.004)):
        with pytest.raises(ValueError, match="not the burst-free model"):
            decoder.compile_decoder_for_dem(dem=quiet_dem(other))


def test_diagnose_finds_a_burst_in_the_file_it_searches(tmp_path):
    """The burst once raised the automatic threshold above itself."""
    c = memory(d=5, r=15)
    shots = c.compile_detector_sampler(seed=2).sample(8000)
    path = tmp_path / "events.b8"

    def search():
        stim.write_shot_data_file(data=shots, path=str(path), format="b8", num_detectors=c.num_detectors)
        return bw.diagnose(
            bw.Device.from_stim(c), events=str(path), cycle_time_us=1.1, null_shots=2000
        ).summary

    assert search()["events"] == 0
    for k in range(60):
        now = bw.Burst(x=5, y=5, onset=-15 * k, length=4, tau=470, p_depol=0.1, p_meas=0.1)
        shots[4000 + k] = bw.add_bursts(c, burst=now).compile_detector_sampler(seed=k).sample(1)[0]
    assert search()["events"] == 1
