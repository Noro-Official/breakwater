"""How sure are the accuracy results? PACER's event-paired bootstrap on the Fusion Blossom comparison.

    python benchmarks/fusion_blossom/significance.py --out significance.json

Each burst is one impact event. Shots are decoded by burst-blind PyMatching (D0), burst-aware PyMatching
and burst-aware Fusion Blossom, and each event keeps a joint table of which decoders failed on which shots.
Intervals come from `StratifiedEventBootstrap.replicates_paired`, the estimator of PACER's publication
package: events are resampled, and inside each event the shots are redrawn once for both decoders, so the
interval reflects that they decoded the same shots. All events here are one stratum (impact points drawn
uniformly over the patch).

Two parts:
  base      the same bursts and shots as compare.py (16 bursts x 500 shots per setting), all three decoders.
  extended  more bursts and shots (default 64 x 2000) for D0 against burst-aware PyMatching only, so the
            gain from burst-aware decoding can be resolved at d = 9 and 11 where the base run sees few
            failures. Fusion Blossom is left out here: base already shows it makes the same predictions.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from compare import TEMPLATES, circuit_for, random_bursts, template_for

import breakwater_qec as bw
from breakwater_qec.bootstrap import StratifiedEventBootstrap, interval
from breakwater_qec.events import EventBank
from breakwater_qec.fusion_decoding import FusionBurstMatching
from breakwater_qec.stim_burst import add_burst


def joint(fail_a: np.ndarray, fail_b: np.ndarray) -> list[int]:
    """[both right, only a wrong, only b wrong, both wrong]"""
    return [
        int((~fail_a & ~fail_b).sum()),
        int((fail_a & ~fail_b).sum()),
        int((~fail_a & fail_b).sum()),
        int((fail_a & fail_b).sum()),
    ]


def _upper95(k: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound on a rate seen k times in n."""
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(0.95, k + 1, n - k))


def summarise(tables: list[list[int]], key: str, n_boot: int) -> dict:
    tab = np.array(tables)
    bank = EventBank(stratum=np.zeros(len(tab), int), pool_counts=np.array([len(tab)]), sha256="synthetic")
    boot = StratifiedEventBootstrap(bank, n_boot=n_boot)
    n = tab.sum(1)
    pa = float(((tab[:, 1] + tab[:, 3]) / n).mean())
    pb = float(((tab[:, 2] + tab[:, 3]) / n).mean())
    ra, rb = boot.replicates_paired(tab, key)
    diff = ra - rb
    with np.errstate(divide="ignore", invalid="ignore"):
        cut = np.where(ra > 0, 1 - rb / ra, np.nan)
    return dict(
        events=len(tab),
        shots=int(n.sum()),
        fail_a=int((tab[:, 1] + tab[:, 3]).sum()),
        fail_b=int((tab[:, 2] + tab[:, 3]).sum()),
        only_a=int(tab[:, 1].sum()),
        only_b=int(tab[:, 2].sum()),
        rate_a=pa,
        rate_b=pb,
        diff=pa - pb,
        diff_ci=interval(diff),
        reduction=(1 - pb / pa) if pa > 0 else None,
        reduction_ci=interval(cut) if pa > 0 else None,
        share_replicates_no_gain=float((diff <= 0).mean()),
        failure_disagreements=int(tab[:, 1].sum() + tab[:, 2].sum()),
        disagreement_rate_upper95=_upper95(int(tab[:, 1].sum() + tab[:, 2].sum()), int(n.sum())),
    )


def run(d: int, name: str, n_bursts: int, shots: int, seed: int, with_fusion: bool, n_boot: int) -> dict:
    rng = np.random.default_rng(seed)
    circuit = circuit_for(d)
    template = template_for(circuit, TEMPLATES[name])
    model = bw.drop_in.burst_model(circuit)
    fbm = FusionBurstMatching(model) if with_fusion else None
    d0 = model.matching(None)
    bursts = random_bursts(circuit, template, n_bursts, rng)
    t_d0_pm, t_pm_fb = [], []
    for i, b in enumerate(bursts):
        det, obs = (
            add_burst(circuit, b)
            .compile_detector_sampler(seed=seed * 1000 + i)
            .sample(shots, separate_observables=True)
        )
        f0 = (d0.decode_batch(det) != obs).any(1)
        fpm = (model.matching(b).decode_batch(det) != obs).any(1)
        t_d0_pm.append(joint(f0, fpm))
        if fbm is not None:
            ffb = (fbm.decode_batch(det, b) != obs).any(1)
            t_pm_fb.append(joint(fpm, ffb))
    out = dict(
        distance=d,
        template=name,
        bursts=n_bursts,
        shots_per_burst=shots,
        burst_blind_vs_aware=summarise(t_d0_pm, f"{name}|{d}|D0|PM", n_boot),
    )
    if fbm is not None:
        out["pymatching_vs_fusion"] = summarise(t_pm_fb, f"{name}|{d}|PM|FB", n_boot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distances", type=int, nargs="*", default=[5, 7, 9, 11])
    ap.add_argument("--templates", nargs="+", default=list(TEMPLATES))
    ap.add_argument("--bursts", type=int, default=16)
    ap.add_argument("--shots", type=int, default=500)
    ap.add_argument("--ext-distances", type=int, nargs="*", default=[7, 9, 11])
    ap.add_argument("--ext-bursts", type=int, default=64)
    ap.add_argument("--ext-shots", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", default="significance.json")
    a = ap.parse_args()
    res = dict(meta=dict(vars(a), out="significance.json"), base=[], extended=[])
    for d in a.distances:
        for name in a.templates:
            t = time.perf_counter()
            # same seed as compare.py, so the base run decodes the same bursts and shots
            res["base"].append(run(d, name, a.bursts, a.shots, a.seed + d, True, a.n_boot))
            print(f"base d={d} {name}: {time.perf_counter() - t:.0f} s", flush=True)
    for d in a.ext_distances:
        for name in a.templates:
            t = time.perf_counter()
            # a different seed, so the extended run is an independent sample
            res["extended"].append(
                run(d, name, a.ext_bursts, a.ext_shots, a.seed + 1000 + d, False, a.n_boot)
            )
            print(f"extended d={d} {name}: {time.perf_counter() - t:.0f} s", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
