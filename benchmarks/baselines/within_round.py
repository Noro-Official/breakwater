"""Does the gain depend on when in a round a burst's errors land?

    python benchmarks/baselines/within_round.py --out benchmarks/baselines/within_round.json     # about 10 minutes

Breakwater puts a round's burst errors on every qubit at the start of the round, and its decoder assumes the same. On a
chip they arrive all through the round. Here the headline burst (strength 0.1, d = 5 and 7, see run.py) is injected
three ways with the same error probability per qubit per round: by `add_bursts`, at the round's first TICK, and shared
equally between all its TICKs. The decoder is `BurstAwareDecoder(circuit)` with no settings.
"""

import argparse
import json
import math
from pathlib import Path

import stim
from run import NOISE

import breakwater_qec as bw


def inject(circuit, burst, share: bool):
    """`circuit` with the burst at the first TICK of each round, or shared between the round's TICKs."""
    flat, xy = circuit.flattened(), circuit.get_final_qubit_coordinates()
    rounds = sum(i.name == "MR" for i in flat)
    parts = round(circuit.num_ticks / rounds) if share else 1
    out, now, first = stim.Circuit(), 0, True
    for inst in flat:
        out.append(inst)
        if inst.name == "MR":
            now, first = now + 1, True
        if inst.name != "TICK" or not (share or first):
            continue
        first = False
        for q, (x, y) in xy.items():
            p = burst.p_depol * math.exp(
                -math.hypot(x - burst.x, y - burst.y) / burst.length - now / burst.tau
            )
            p = 0.75 * (1 - (1 - 4 * p / 3) ** (1 / parts))
            if p > 1e-9:
                out.append("DEPOLARIZE1", [q], p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shots", type=int, default=90_000)
    a = ap.parse_args()
    rows = []
    for d in (5, 7):
        c = stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=3 * d, **NOISE)
        decoder = bw.BurstAwareDecoder(c)
        where = bw.drop_in.burst_model(c).positions()
        lo, mid = where.min(0), (where.min(0) + where.max(0)) / 2
        unit = bw.drop_in.neighbour_spacing(c)
        for name in ("add_bursts", "first TICK", "every TICK"):
            blind = ours = n = 0
            for k, at in enumerate((mid, (lo + 3 * mid) / 4, lo)):
                b = bw.Burst(
                    x=float(at[0]), y=float(at[1]), onset=0, length=1.8 * unit, tau=1.5 * d, p_depol=0.1
                )
                noisy = (
                    bw.add_bursts(c, burst=b) if name == "add_bursts" else inject(c, b, name == "every TICK")
                )
                shots, obs = noisy.compile_detector_sampler(seed=k).sample(
                    a.shots // 3, separate_observables=True
                )
                blind += int((decoder.quiet.decode_batch(shots).reshape(obs.shape) != obs).sum())
                ours += int((decoder.decode_batch(shots) != obs).sum())
                n += len(shots)
            rows.append(
                {"d": d, "errors_at": name, "shots": n, "pymatching_correlated": blind, "breakwater": ours}
            )
            print(rows[-1], "ratio", round(ours / blind, 3), flush=True)
            a.out.write_text(json.dumps({"rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
