"""A long burst decaying over many shots: weight tables for Fusion Blossom against matchers for PyMatching.

    python benchmarks/fusion_blossom/cache.py --out cache.json

After an impact that is detected (PACER's trigger case), the burst is known except for how far it has
decayed, and that changes from shot to shot. Instead of computing new weights for every shot, both backends
can precompute one entry per point of a grid in burst age and use the nearest entry for each shot:
Fusion Blossom stores a list of changed edge weights, PyMatching stores a whole matcher.

For each distance, with the long template from compare.py (517 us decay at a 1.1 us cycle):
  accuracy  shots from impact to three decay times later, decoded with exact weights for each shot and with
            the nearest grid entry for several grid steps (PyMatching is used for this part; compare.py shows
            Fusion Blossom makes the same predictions).
  time      a single shot per age, medians: PyMatching rebuilding, Fusion Blossom computing new weights,
            and each backend with a cached entry.
  memory    bytes per cached entry: PyMatching from the process's resident memory over 24 matchers,
            Fusion Blossom as two int32 arrays (edge index, weight) per entry.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
from compare import TEMPLATES, circuit_for, random_bursts, template_for

import breakwater_qec as bw
from breakwater_qec.fusion_decoding import FusionBurstMatching
from breakwater_qec.stim_burst import add_burst


def rss_bytes() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


def run(d: int, n_sites: int, shots: int, decays: float, steps: list[float], seed: int) -> dict:
    rng = np.random.default_rng(seed)
    circuit = circuit_for(d)
    rounds = 3 * d
    template = template_for(circuit, TEMPLATES["willow_fit_p0.05"])
    tau = template.tau
    model = bw.drop_in.burst_model(circuit)
    fbm = FusionBurstMatching(model)
    d0 = model.matching(None)
    n_ages = int(np.ceil(decays * tau / rounds))
    grids = {g: g * rounds for g in steps}  # grid step in shots -> in rounds

    fails = {"burst_blind": 0, "exact": 0, **{f"grid_{g}": 0 for g in steps}}
    total = 0
    t = {k: [] for k in ("pm_rebuild", "fb_new_weights", "pm_cached", "fb_cached", "pm_entry", "fb_entry")}
    edges_changed = []
    for s, site in enumerate(random_bursts(circuit, template, n_sites, rng)):
        start = -rng.uniform(0, rounds)  # impact somewhere inside the shot before shot 0
        pm_cache: dict = {g: {} for g in steps}
        fb_cache: dict = {}
        for k in range(n_ages):
            onset = start - k * rounds  # burst age at the start of shot k is -onset rounds
            b = replace(site, onset=float(onset))
            det, obs = (
                add_burst(circuit, b)
                .compile_detector_sampler(seed=seed * 100000 + s * 1000 + k)
                .sample(shots, separate_observables=True)
            )
            total += shots
            fails["burst_blind"] += int((d0.decode_batch(det) != obs).any(1).sum())
            fails["exact"] += int((model.matching(b).decode_batch(det) != obs).any(1).sum())
            for g, step in grids.items():
                key = round(onset / step)
                if key not in pm_cache[g]:
                    pm_cache[g][key] = model.matching(replace(site, onset=float(key * step)))
                fails[f"grid_{g}"] += int((pm_cache[g][key].decode_batch(det) != obs).any(1).sum())

            # timing on one shot of this age, cached entries on the finest grid
            one = det[0]
            step0 = grids[steps[0]]
            key = round(onset / step0)
            tb = replace(site, onset=float(key * step0))
            x = time.perf_counter()
            m = model.matching(tb)
            m.decode(np.zeros_like(one))
            t["pm_entry"].append(time.perf_counter() - x)
            x = time.perf_counter()
            w = fbm.weights(tb)
            t["fb_entry"].append(time.perf_counter() - x)
            fb_cache[key] = w
            edges_changed.append(len(w.dynamic))
            order = [0, 1] if k % 2 else [1, 0]
            for o in order:
                if o == 0:
                    x = time.perf_counter()
                    model.matching(b).decode(one)
                    t["pm_rebuild"].append(time.perf_counter() - x)
                    x = time.perf_counter()
                    m.decode(one)
                    t["pm_cached"].append(time.perf_counter() - x)
                else:
                    x = time.perf_counter()
                    fbm.decode_with(one, fbm.weights(b))
                    t["fb_new_weights"].append(time.perf_counter() - x)
                    x = time.perf_counter()
                    fbm.decode_with(one, w)
                    t["fb_cached"].append(time.perf_counter() - x)

    # memory per cached entry
    probe = random_bursts(circuit, template, 24, rng)
    keep = []
    before = rss_bytes()
    for b in probe:
        m = model.matching(b)
        m.decode(np.zeros(circuit.num_detectors, np.uint8))
        keep.append(m)
    pm_bytes = (rss_bytes() - before) / len(keep)
    del keep
    compact = [
        (np.array([i for i, _ in w.dynamic], np.int32), np.array([v for _, v in w.dynamic], np.int32))
        for w in (fbm.weights(b) for b in probe)
    ]
    fb_bytes = float(np.mean([a.nbytes + v.nbytes for a, v in compact]))

    med = {k: float(np.median(v)) for k, v in t.items()}
    return dict(
        distance=d,
        rounds_per_shot=rounds,
        tau_rounds=tau,
        ages=n_ages,
        sites=n_sites,
        shots_per_age=shots,
        total_shots=total,
        failures=fails,
        grid_steps_in_shots=steps,
        entries_per_site_per_decay_time={g: tau / (g * rounds) for g in steps},
        median_s=med,
        median_edges_changed=float(np.median(edges_changed)),
        graph_edges=fbm.n_pairs,
        bytes_per_entry=dict(pymatching=pm_bytes, fusion_blossom=fb_bytes),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=int, nargs="+", default=[7, 9, 11])
    ap.add_argument("--sites", type=int, default=4)
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--decays", type=float, default=3.0)
    ap.add_argument("--steps", type=float, nargs="+", default=[0.25, 1.0, 4.0, 16.0])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", default="cache.json")
    a = ap.parse_args()
    res = dict(meta=dict(vars(a), out="cache.json"), results=[])
    for d in a.distances:
        x = time.perf_counter()
        res["results"].append(run(d, a.sites, a.shots, a.decays, a.steps, a.seed + d))
        print(f"d={d}: {time.perf_counter() - x:.0f} s", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
