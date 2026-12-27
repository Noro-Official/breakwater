"""StreamDecoder on a device whose background noise is not what the circuit model says, before and after `calibrate`.

    python benchmarks/baselines/stream_noise.py --out benchmarks/baselines/stream_noise.json     # about 3 minutes

Distance 5, 15 rounds a shot. The decoder is always built for noise 1e-3. "alarms" is the share of 300,000 ordinary shots
decoded with a burst model. Failures are over 1,500 records of 57 shots under a decaying phase burst (strength 0.05).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.stim_burst import Burst, add_burst

ROUNDS, LEAD, SHOTS = 15, 3, 60


def memory(noise=1.0, readout=1.0):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=5, rounds=ROUNDS,
        after_clifford_depolarization=1e-3 * noise, before_measure_flip_probability=1e-3 * noise * readout,
    )  # fmt: skip


def records(circuit, n, seed, **strength):
    b0 = Burst(x=3.3, y=6.1, onset=LEAD * ROUNDS, length=2.55, tau=470, **strength)
    det, obs = [], []
    for i in range(SHOTS):
        c = add_burst(circuit, b0.shifted(i * ROUNDS)) if i >= LEAD else circuit
        x, y = c.compile_detector_sampler(seed=seed + i).sample(n, separate_observables=True)
        det.append(x), obs.append(y)
    return np.stack(det, 1), np.stack(obs, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    model, rows = memory(), []
    devices = {
        "as modelled": model,
        "1.5 times noisier": memory(1.5),
        "2 times noisier": memory(2),
        "readout 5 times worse": memory(1, 5),
    }
    for name, device in devices.items():
        ordinary = device.compile_detector_sampler(seed=51).sample(300_000).reshape(300, 1000, -1)
        det, obs = records(device, 1500, 700, p_phase=0.05)
        flat = det.reshape(-1, det.shape[2])
        clean = device.compile_detector_sampler(seed=52).sample(60_000)
        dirty = clean.copy()
        dirty[20_000 : 20_000 + SHOTS] = records(device, 1, 900, p_depol=0.05)[0][0]
        for how, shots in (
            ("model only", None),
            ("calibrated", clean),
            ("calibrated, a burst among the shots", dirty),
        ):
            dec = bw.StreamDecoder(model)
            if shots is not None:
                dec.calibrate(shots)

            def failures(p, truth=obs):
                return int((np.asarray(p).reshape(truth.shape) != truth).any(2)[:, LEAD:].sum())

            alarms = float((dec.choose(ordinary) >= 0).mean())
            dec.reset()
            rows.append(
                dict(
                    device=name, decoder=how, alarms=alarms, shots=1500 * (SHOTS - LEAD),
                    pymatching=failures(dec.single.quiet.decode_batch(flat)),
                    one_shot_at_a_time=failures(dec.single.decode_batch(flat)), stream=failures(dec.decode_batch(det)),
                )
            )  # fmt: skip
            print(rows[-1], flush=True)
            if a.out:
                a.out.write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
