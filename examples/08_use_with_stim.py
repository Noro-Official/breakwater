"""Breakwater on your own Stim circuit: burst noise on top, then PyMatching with and without a trigger.

    python examples/08_use_with_stim.py

Needs: pip install "breakwater-qec[open]"   (add [sinter] for the sinter part at the end)
"""

import pymatching
import stim

import breakwater_qec as bw


def main():
    # Your circuit, with your own noise model. Any circuit with QUBIT_COORDS works.
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=7,
        rounds=21,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )

    # Bursts like those Breakwater found in Google's 2024 Willow archive (517 us decay, about 35 qubits), at a
    # 1.1 us cycle, hitting near a corner of the patch. That preset reports no per-qubit strength: we pick 5%.
    burst = dict(preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6, at=(3, 3), onset=0)
    noisy = bw.add_bursts(circuit, **burst)
    shots, observed = noisy.compile_detector_sampler(seed=1).sample(20_000, separate_observables=True)

    decoders = {
        "PyMatching, burst-blind": pymatching.Matching.from_detector_error_model(
            circuit.detector_error_model(decompose_errors=True)
        ),
        "PyMatching correlated, burst-blind": bw.burst_matching(circuit),
        "PyMatching, told where and when (trigger)": bw.burst_matching(circuit, **burst),
        "Breakwater, no trigger (estimates the burst)": bw.BurstAwareMatching(
            circuit, preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6
        ),
    }
    print("logical failure rate per shot during the burst:")
    for name, decoder in decoders.items():
        rate = (decoder.decode_batch(shots) != observed).any(axis=1).mean()
        print(f"  {name:<46} {rate:.4f}")

    # The same three decoders through sinter, if it is installed (pip install "breakwater-qec[sinter]").
    try:
        import sinter
    except ImportError:
        return
    from importlib.metadata import version

    if tuple(int(x) for x in version("sinter").split(".")[:2]) < (1, 16):
        print(
            "\nsinter part skipped: sinter < 1.16 cannot run collect with NumPy >= 2.4 (pip install 'sinter>=1.16')"
        )
        return
    from breakwater_qec import sinter_decoders
    from breakwater_qec.stim_burst import sinter_tasks

    template = bw.preset_burst(circuit, "willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6)
    tasks = sinter_tasks(circuit, [bw.preset_burst(circuit, **burst)], decoders=("D0", "E", "F"))
    stats = sinter.collect(
        tasks=tasks,
        decoders=["pymatching-correlated"],
        custom_decoders=sinter_decoders.decoders(template, [circuit]),
        num_workers=2,
        max_shots=5_000,
    )
    print("\nsinter (D0 burst-blind, E Breakwater without trigger, F told the burst):")
    for s in sorted(stats, key=lambda s: s.json_metadata["decoder"]):
        print(f"  {s.json_metadata['decoder']}: {s.errors / s.shots:.4f} over {s.shots} shots")


if __name__ == "__main__":  # sinter starts worker processes, which re-import this file
    main()
