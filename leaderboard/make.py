"""Make the leaderboard's shots. Only the maintainer runs this, once per version.

    python leaderboard/make.py --answers ~/leaderboard-answers.npz

The shots go to leaderboard/tasks/. The test answers go to --answers, which must stay out of the repository, and only
its SHA-256 is written next to the tasks. The seed is drawn from the operating system and stored with the answers, so
nobody can rebuild them from this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOISE = dict(after_clifford_depolarization=1e-3, before_measure_flip_probability=1e-3)
PER_BURST = 10  # shots that share one burst, then shuffled

# length: decay length in units of the distance between neighbouring qubits. tau: decay time in rounds.
TASKS = {
    "surface_d5": dict(d=5, length=(1.0, 3.0), tau=(4, 15), p_depol=(0.05, 0.2), test=40_000, dev=10_000),
    "surface_d7": dict(d=7, length=(1.0, 3.0), tau=(5, 20), p_depol=(0.05, 0.3), test=40_000, dev=10_000),
    "surface_d7_long": dict(
        d=7, length=(3.0, 8.0), tau=(40, 400), p_depol=(0.01, 0.06), test=40_000, dev=10_000
    ),
}


def shots(circuit, spec: dict, n: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Half quiet shots, half with a burst: events, answers, whether a burst hit, answers when told the burst."""
    import breakwater_qec as bw

    model = bw.drop_in.burst_model(circuit)
    xy, unit = model.positions(), bw.drop_in.neighbour_spacing(circuit)
    lo, hi = xy.min(0), xy.max(0)
    seed = lambda: int(rng.integers(2**62))
    quiet = n // 2
    det, obs = circuit.compile_detector_sampler(seed=seed()).sample(quiet, separate_observables=True)
    parts = [(det, obs, model.matching(None, correlated=True).decode_batch(det))]
    for _ in range((n - quiet) // PER_BURST):
        x, y = rng.uniform(lo, hi)
        b = bw.Burst(
            x=float(x),
            y=float(y),
            onset=int(rng.integers(0, 2 * spec["d"])),
            length=unit * float(rng.uniform(*spec["length"])),
            tau=float(np.exp(rng.uniform(*np.log(spec["tau"])))),
            p_depol=float(rng.uniform(*spec["p_depol"])),
        )
        sampler = bw.add_bursts(circuit, burst=b).compile_detector_sampler(seed=seed())
        det, obs = sampler.sample(PER_BURST, separate_observables=True)
        parts.append((det, obs, model.matching(b, correlated=True).decode_batch(det)))
    det, obs, told = (np.concatenate(p) for p in zip(*parts, strict=True))
    order = rng.permutation(len(det))
    burst = np.arange(len(det)) >= quiet
    return det[order], obs[order, 0], burst[order], np.asarray(told)[order, 0]


def main() -> None:
    import stim

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--answers", required=True, help="where to put the sealed answers, outside the repository"
    )
    a = ap.parse_args()
    out = Path(a.answers).expanduser().resolve()
    if HERE.parent in out.parents:
        raise SystemExit("keep the answers outside the repository")
    seed = secrets.randbits(128)
    sealed: dict[str, np.ndarray] = {"seed": np.array(str(seed))}
    index = {}
    for k, (name, spec) in enumerate(TASKS.items()):
        rng = np.random.default_rng([seed, k])
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_x", distance=spec["d"], rounds=3 * spec["d"], **NOISE
        )
        folder = HERE / "tasks" / name
        folder.mkdir(parents=True, exist_ok=True)
        circuit.to_file(folder / "circuit.stim")
        det, obs, burst, _ = shots(circuit, spec, spec["dev"], rng)
        np.savez_compressed(folder / "dev.npz", events=np.packbits(det, axis=1), answers=obs, burst=burst)
        det, obs, burst, told = shots(circuit, spec, spec["test"], rng)
        np.savez_compressed(folder / "test.npz", events=np.packbits(det, axis=1))
        sealed |= {f"{name}/answers": obs, f"{name}/burst": burst, f"{name}/told": told}
        index[name] = {"detectors": circuit.num_detectors, "test": spec["test"], "dev": spec["dev"]}
        print(name, "done", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **sealed)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (HERE / "tasks" / "index.json").write_text(
        json.dumps({"answers_sha256": digest, "tasks": index}, indent=1) + "\n"
    )
    print(f"answers: {out}\nsha256: {digest}")


if __name__ == "__main__":
    main()
