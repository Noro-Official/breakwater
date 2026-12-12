"""Burst-aware decoding on Fusion Blossom against burst-aware PyMatching, on the same burst shots.

    python benchmarks/fusion_blossom/compare.py --out results.json

Needs: pip install "breakwater-qec[open]" fusion-blossom

For each distance and burst template it samples bursts at random impact points and onsets, then decodes
the same shots four ways and records logical failures and wall-clock time (single thread, this machine):

  trigger   the burst is known (as from a muon detector or monitor).
            PyMatching: a matcher built for the burst (`BurstModel.matching`, plus the solver setup PyMatching
            does on its first decode), then decode_batch.
            Fusion Blossom: one solver for the circuit; the burst's changed weights sent with each syndrome.
            Also timed: a new burst for every shot (build or reweight, then decode one shot).
  no trigger  decoder E (`BurstAwareDecoder`): both backends use the same candidate scores and threshold, so
            they pick the same burst per shot; PyMatching matches with cached rebuilt matchers, Fusion
            Blossom with cached dynamic weights.

Also: burst-blind PyMatching (D0) for reference, burst-free shots through decoder E, and the integer weight
of each backend's correction on a sample of shots (both are exact minimum-weight matchings, so the weights
should agree up to integer rounding).
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, replace
from importlib.metadata import version

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.burst_decode import BurstAwareDecoder
from breakwater_qec.fusion_decoding import FusionBurstAware, FusionBurstMatching
from breakwater_qec.stim_burst import Burst, add_burst

TEMPLATES = {
    # example 08's burst: the Willow archive fit (517 us decay, ~35 qubits) at a 1.1 us cycle, 5% depolarising
    "willow_fit_p0.05": dict(preset="willow_repetition_2024_fit", p_depol=0.05, cycle_time_s=1.1e-6),
    # a short, local burst that starts and fades inside the shot
    "short_local": Burst(x=0, y=0, onset=0, length=3.0, tau=8.0, p_depol=0.1),
}


def circuit_for(d: int) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=3 * d,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )


def template_for(circuit, spec) -> Burst:
    return spec if isinstance(spec, Burst) else bw.preset_burst(circuit, **spec)


def random_bursts(circuit, template: Burst, n: int, rng) -> list[Burst]:
    xy = np.array([c[:2] for c in circuit.get_final_qubit_coordinates().values()], float)
    lo, hi = xy.min(0), xy.max(0)
    rounds = int(max(c[-1] for c in circuit.get_detector_coordinates().values())) + 1
    out = []
    for _ in range(n):
        x, y = rng.uniform(lo, hi)
        # long bursts: anywhere from well before the shot to its middle; short ones: inside the shot
        onset = (
            rng.uniform(-template.tau, rounds / 2) if template.tau > rounds else rng.uniform(0, rounds / 2)
        )
        out.append(replace(template, x=float(x), y=float(y), onset=float(onset)))
    return out


def fails(pred, obs) -> int:
    return int((np.asarray(pred) != obs).any(1).sum())


def correction_weight_pm(m, row) -> float:
    total = 0.0
    for a, b in m.decode_to_edges_array(row):
        a, b = int(a), int(b)
        total += m.get_boundary_edge_data(a)["weight"] if b == -1 else m.get_edge_data(a, b)["weight"]
    return total


def run(d: int, name: str, spec, n_bursts: int, shots: int, quiet_shots: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    circuit = circuit_for(d)
    template = template_for(circuit, spec)
    t = time.perf_counter()
    model = bw.drop_in.burst_model(circuit)
    t_model = time.perf_counter() - t
    t = time.perf_counter()
    fbm = FusionBurstMatching(model)
    t_fb_init = time.perf_counter() - t
    d0 = model.matching(None)
    bursts = random_bursts(circuit, template, n_bursts, rng)

    trig = dict(
        fail_d0=0,
        fail_pm=0,
        fail_fb=0,
        disagree=0,
        shots=0,
        t_pm_build=[],
        t_pm_decode=[],
        t_fb_weights=[],
        t_fb_decode=[],
        t_pm_loop=[],
        t_pm_one=[],
        t_fb_one=[],
        dynamic_edges=[],
    )
    weight_gap = []
    samples = []
    for i, b in enumerate(bursts):
        noisy = add_burst(circuit, b)
        det, obs = noisy.compile_detector_sampler(seed=seed * 1000 + i).sample(
            shots, separate_observables=True
        )
        samples.append((det, obs))
        t = time.perf_counter()
        pm = model.matching(b)
        pm.decode(np.zeros(circuit.num_detectors, np.uint8))  # PyMatching sets up its solver on first decode
        trig["t_pm_build"].append(time.perf_counter() - t)
        # a new burst for a single shot (a trigger whose burst has decayed since the last shot): build or
        # reweight, then decode that one shot; the two backends alternate who goes first
        one = det[:1]

        def pm_one(b=b, one=one):
            t = time.perf_counter()
            model.matching(b).decode(one[0])
            return time.perf_counter() - t

        def fb_one(b=b, one=one):
            t = time.perf_counter()
            fbm.decode_with(one, fbm.weights(b))
            return time.perf_counter() - t

        if i % 2:
            trig["t_pm_one"].append(pm_one())
            trig["t_fb_one"].append(fb_one())
        else:
            trig["t_fb_one"].append(fb_one())
            trig["t_pm_one"].append(pm_one())
        t = time.perf_counter()
        ppm = pm.decode_batch(det)
        trig["t_pm_decode"].append((time.perf_counter() - t) / shots)
        k = min(shots, 200)
        t = time.perf_counter()
        for row in det[:k]:
            pm.decode(row)
        trig["t_pm_loop"].append((time.perf_counter() - t) / k)
        t = time.perf_counter()
        w = fbm.weights(b)
        trig["t_fb_weights"].append(time.perf_counter() - t)
        trig["dynamic_edges"].append(len(w.dynamic))
        t = time.perf_counter()
        pfb = fbm.decode_with(det, w)
        trig["t_fb_decode"].append((time.perf_counter() - t) / shots)
        trig["fail_d0"] += fails(d0.decode_batch(det), obs)
        trig["fail_pm"] += fails(ppm, obs)
        trig["fail_fb"] += fails(pfb, obs)
        trig["disagree"] += int((ppm != pfb).any(1).sum())
        trig["shots"] += shots
        # same integer graph check: weight of each backend's correction under PyMatching's own weights
        fw = fbm.float_weights(b)
        for row in det[:20]:
            cols = fbm.solve_edges(np.flatnonzero(row), w)
            weight_gap.append(float(fw[cols].sum() - correction_weight_pm(pm, row)))

    # no trigger: decoder E with both backends
    t = time.perf_counter()
    dec = BurstAwareDecoder(circuit, template, model=model, seed=seed)
    t_e_build = time.perf_counter() - t
    fe = FusionBurstAware(dec)
    noe = dict(fail_pm=0, fail_fb=0, disagree=0, shots=0, t_pm=0.0, t_fb=0.0, t_scores=0.0)
    for det, obs in samples:
        t = time.perf_counter()
        dec.scores(det)
        noe["t_scores"] += time.perf_counter() - t
        t = time.perf_counter()
        ppm = dec.decode_batch(det)
        noe["t_pm"] += time.perf_counter() - t
        t = time.perf_counter()
        pfb = fe.decode_batch(det)
        noe["t_fb"] += time.perf_counter() - t
        assert (dec.last_choice == fe.last_choice).all()
        noe["fail_pm"] += fails(ppm, obs)
        noe["fail_fb"] += fails(pfb, obs)
        noe["disagree"] += int((ppm != pfb).any(1).sum())
        noe["shots"] += len(det)
    det, obs = circuit.compile_detector_sampler(seed=seed + 99).sample(quiet_shots, separate_observables=True)
    pq, fq = dec.decode_batch(det), fe.decode_batch(det)
    quiet = dict(
        shots=quiet_shots,
        fail_d0=fails(d0.decode_batch(det), obs),
        fail_e_pm=fails(pq, obs),
        fail_e_fb=fails(fq, obs),
        switched=int((dec.last_choice >= 0).sum()),
    )

    def med(x):
        return float(np.median(x))

    gap = np.abs(weight_gap)
    return dict(
        distance=d,
        rounds=3 * d,
        template=name,
        template_burst=asdict(template),
        detectors=circuit.num_detectors,
        graph_edges=fbm.n_pairs,
        bursts=n_bursts,
        shots_per_burst=shots,
        setup_s=dict(burst_model=t_model, fusion_solver=t_fb_init, decoder_e=t_e_build),
        trigger=dict(
            shots=trig["shots"],
            fail_d0=trig["fail_d0"],
            fail_pymatching=trig["fail_pm"],
            fail_fusion=trig["fail_fb"],
            predictions_differ=trig["disagree"],
            median_pm_build_s=med(trig["t_pm_build"]),
            median_pm_decode_per_shot_s=med(trig["t_pm_decode"]),
            median_pm_python_loop_per_shot_s=med(trig["t_pm_loop"]),
            median_fb_weights_s=med(trig["t_fb_weights"]),
            median_fb_decode_per_shot_s=med(trig["t_fb_decode"]),
            median_new_burst_one_shot_pm_s=med(trig["t_pm_one"]),
            median_new_burst_one_shot_fb_s=med(trig["t_fb_one"]),
            median_dynamic_edges=med(trig["dynamic_edges"]),
            correction_weight_gap_max=float(gap.max()),
            correction_weight_gap_over_rounding=int((gap > 0.05).sum()),
            weight_checks=len(gap),
        ),
        no_trigger=dict(
            shots=noe["shots"],
            candidates=len(dec.candidates),
            fail_pymatching=noe["fail_pm"],
            fail_fusion=noe["fail_fb"],
            predictions_differ=noe["disagree"],
            pm_per_shot_s=noe["t_pm"] / noe["shots"],
            fb_per_shot_s=noe["t_fb"] / noe["shots"],
            scores_per_shot_s=noe["t_scores"] / noe["shots"],
        ),
        quiet=quiet,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=int, nargs="+", default=[5, 7, 9])
    ap.add_argument("--templates", nargs="+", default=list(TEMPLATES))
    ap.add_argument("--bursts", type=int, default=16)
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--quiet-shots", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="fusion_vs_pymatching.json")
    a = ap.parse_args()
    rows = []
    for d in a.distances:
        for name in a.templates:
            r = run(d, name, TEMPLATES[name], a.bursts, a.shots, a.quiet_shots, a.seed + d)
            rows.append(r)
            print(json.dumps({k: r[k] for k in ("distance", "template", "trigger", "no_trigger")}, indent=1))
    meta = dict(
        versions={p: version(p) for p in ("breakwater-qec", "fusion-blossom", "pymatching", "stim", "numpy")},
        python=platform.python_version(),
        machine=platform.machine(),
        processor=platform.processor(),
        args=vars(a),
    )
    with open(a.out, "w") as f:
        json.dump(dict(meta=meta, results=rows), f, indent=1, default=sorted)


if __name__ == "__main__":
    main()
