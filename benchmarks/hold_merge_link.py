"""Does it help to decode both ZZ merges together, instead of the second one alone?

    python benchmarks/hold_merge_link.py --out runs/link.json

Same shots, two matchers that know only the background noise: "alone" uses the second merge's outcome and leaves the
two merges unconnected, as in PACER V48; "linked" adds the detector that says both merges measured the same parity.
Impacts of at least 5 keV that start two rounds before the first merge, as in the paper's Table II, Z preparation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pymatching

from breakwater_qec.hold import policy as P
from breakwater_qec.open_model.noise import add_noise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-d", "--distance", type=int, default=9)
    ap.add_argument("--impacts", type=int, default=64)
    ap.add_argument("--shots", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d, rows = a.distance, []
    pop = P.Population(energy=(5.0, 10.0), phase=0.02, onset=d - 1, seed=2026122701)
    for added, again in ((20, d), (50, d), (20, 4), (50, 4)):
        fails, truth = {}, {}
        for name, link in (("alone", False), ("linked", True)):
            op, co = P.compiled(d, "Z", link, gap=added - again, merge_again=again)
            m = pymatching.Matching.from_detector_error_model(
                add_noise(co, 1e-3).detector_error_model(decompose_errors=True), enable_correlations=True
            )
            per, obs_all = [], []
            for i, b in enumerate(pop.draw(op, a.impacts)):
                sampler = add_noise(co, 1e-3, b).compile_detector_sampler(seed=2026122702 + i)
                det, obs = sampler.sample(a.shots, separate_observables=True)
                per.append(int((m.decode_batch(det, enable_correlations=True) != obs).any(1).sum()))
                obs_all.append(obs)
            fails[name], truth[name] = np.array(per), np.array(obs_all)
        assert (truth["alone"] == truth["linked"]).all(), "the two matchers must see the same shots"
        x, y = fails["alone"], fails["linked"]
        draws = np.random.default_rng(0).integers(0, a.impacts, (20000, a.impacts))
        ratio = np.percentile(y[draws].sum(1) / np.maximum(x[draws].sum(1), 1), [2.5, 97.5])
        rows.append(
            {"added": added, "merge_again": again, "shots": a.impacts * a.shots, "alone": int(x.sum()),
             "linked": int(y.sum()), "ratio_95": ratio.tolist()}
        )  # fmt: skip
        print(rows[-1], flush=True)
    Path(a.out).write_text(json.dumps({"distance": d, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
