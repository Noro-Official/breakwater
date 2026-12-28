"""What should a decoder assume about when in a round a burst's errors land?

    python benchmarks/baselines/through_round.py choose  --out benchmarks/baselines/through_round_choose.json
    python benchmarks/baselines/through_round.py confirm --out benchmarks/baselines/through_round.json
    python benchmarks/baselines/through_round.py stream  --out benchmarks/baselines/through_round_stream.json

`Burst.through_round` is the share of a round's errors that arrive evenly through its layers; the rest land at its
start. Nobody knows it for a real device, so the same random bursts are simulated with 0, 0.4 and 1, and decoded by
Breakwater's search with different assumptions. `choose` compares the assumptions and is what the default (0.5) was
picked from. `confirm` tests that default against the old one (0) on other bursts, with more shots. `stream` does the
same for `StreamDecoder`, with bursts that outlast a shot. Every decoder sees the same shots. Intervals resample
whole bursts.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec import burst_decode, stream
from breakwater_qec.burst_reweight import BurstModel
from breakwater_qec.stim_burst import Burst, add_burst

NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
SIMULATED = (0.0, 0.4, 1.0)
# distance, bursts, shots per burst and per timing, seed, assumptions ("0+1" searches both at once)
RUNS = {
    "choose": [
        (5, 40, 2000, 1, ("0", "0.25", "0.5", "0.75", "1", "0+0.5", "0+1")),
        (7, 14, 3000, 2, ("0", "0.5", "1", "0+1")),
    ],
    "confirm": [(5, 80, 5000, 101, ("0", "0.5")), (7, 50, 5000, 102, ("0", "0.5"))],
}


def circuit(d):
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3 * d, **NOISE)


def search(c, model, assume: str):
    shares = [float(x) for x in assume.split("+")]
    kinds = [replace(t, through_round=s) for s in shares for t in burst_decode.default_templates(model)]
    return burst_decode.BurstAwareDecoder(
        c, kinds, model=model, candidates=burst_decode.default_candidates(model, kinds),
        correlated=True, confirm=True, quiet_switch_rate=1e-4, cache_size=200,
    )  # fmt: skip


def failures(decoder, shots, obs) -> int:
    return int((np.asarray(decoder.decode_batch(shots)).reshape(obs.shape) != obs).any(-1).sum())


def summary(d, share, n, names, rows) -> dict:
    """`rows`: one line per burst, failures of correlated PyMatching first and then of `names`."""
    r = np.array(rows, float)
    pick = np.random.default_rng(0).integers(0, len(r), (2000, len(r)))
    sums = r[pick].sum(1)
    ratio = sums[:, 1:] / np.maximum(sums[:, :1], 1)
    total = r.sum(0)
    out = {"d": d, "through_round": share, "bursts": len(r), "shots": n * len(r), "pymatching": int(total[0])}
    for j, name in enumerate(names):
        lo, hi = np.quantile(ratio[:, j], [0.025, 0.975])
        out[name] = {
            "failures": int(total[j + 1]),
            "ratio": round(float(total[j + 1] / total[0]), 3),
            "interval": [round(float(lo), 3), round(float(hi), 3)],
        }
    return out


def one_shot(d, bursts, n, seed, assume):
    c = circuit(d)
    model = BurstModel(c)
    decoders = {a: search(c, model, a) for a in assume}
    blind = next(iter(decoders.values())).quiet
    rng = np.random.default_rng(seed)
    rows = {s: [] for s in SIMULATED}
    for _ in range(bursts):
        x, y = rng.uniform(1, 2 * d - 1, 2)
        b0 = Burst(
            x=float(x), y=float(y), onset=int(rng.integers(0, 2 * d)), length=2**0.5 * float(rng.uniform(1, 3)),
            tau=float(np.exp(rng.uniform(np.log(4), np.log(15)))),
            p_depol=float(rng.uniform(0.05, 0.15) if d == 5 else rng.uniform(0.08, 0.18)),
        )  # fmt: skip
        for s in SIMULATED:
            b = replace(b0, through_round=s)
            sampler = add_burst(c, b).compile_detector_sampler(seed=int(rng.integers(2**60)))
            shots, obs = sampler.sample(n, separate_observables=True)
            told = model.decoder(b, "matching", correlated=True)
            rows[s].append([failures(k, shots, obs) for k in (blind, told, *decoders.values())])
    return [summary(d, s, n, ["told the burst", *assume], r) for s, r in rows.items()]


def old_stream(c):
    """`StreamDecoder` as it was before `through_round`: every error at the start of its round."""
    keep = stream.for_search
    stream.for_search = lambda b: replace(b, through_round=0.0)
    try:
        return bw.StreamDecoder(c)
    finally:
        stream.for_search = keep


def many_shots(d, bursts, n, seed, lead=3, length=20):
    """`n` records per burst: `lead` ordinary shots, then `length` shots under one burst."""
    c = circuit(d)
    decoders = {"0": old_stream(c), "0.5": bw.StreamDecoder(c)}
    rng, rounds, unit = np.random.default_rng(seed), 3 * d, bw.drop_in.neighbour_spacing(c)
    rows = {s: [] for s in SIMULATED}
    for _ in range(bursts):
        x, y = rng.uniform(1, 2 * d - 1, 2)
        b0 = Burst(
            x=float(x), y=float(y), onset=float(rng.integers(rounds)), length=unit * float(rng.uniform(1.5, 3.5)),
            tau=470.0, p_depol=float(rng.uniform(0.02, 0.06)),
        )  # fmt: skip
        for s in SIMULATED:
            b = replace(b0, through_round=s)
            parts = [c] * lead + [add_burst(c, b.shifted(i * rounds)) for i in range(length)]
            got = [
                p.compile_detector_sampler(seed=int(rng.integers(2**60))).sample(n, separate_observables=True)
                for p in parts
            ]
            shots, obs = np.stack([g[0] for g in got], 1), np.stack([g[1] for g in got], 1)
            blind = decoders["0"].single.quiet
            line = [
                failures(blind, shots[:, lead:].reshape(-1, shots.shape[2]), obs[:, lead:].reshape(-1, 1))
            ]
            for k in decoders.values():
                k.reset()
                pred = np.asarray(k.decode_batch(shots)).reshape(obs.shape)
                line.append(int((pred != obs)[:, lead:].any(-1).sum()))
            rows[s].append(line)
    return [summary(d, s, n * length, list(decoders), r) for s, r in rows.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=[*RUNS, "stream"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = []
    for job in RUNS.get(a.what, [(5, 40, 100, 201), (7, 24, 150, 202)]):
        out += many_shots(*job) if a.what == "stream" else one_shot(*job)
        for row in out[-len(SIMULATED) :]:
            print(json.dumps(row), flush=True)
        a.out.write_text(json.dumps({"rows": out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
