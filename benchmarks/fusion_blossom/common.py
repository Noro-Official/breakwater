"""Circuits, burst templates and burst sampling shared by the Fusion Blossom benchmarks."""

from __future__ import annotations

import json
import platform
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import stim

import breakwater_qec as bw
from breakwater_qec.stim_burst import Burst

RESULTS = Path(__file__).resolve().parent / "results"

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


def provenance(args) -> dict:
    """Package versions, platform and the run's arguments, with the output named relative to results/."""
    a = dict(vars(args))
    a["out"] = Path(a["out"]).name
    return dict(
        versions={p: version(p) for p in ("breakwater-qec", "fusion-blossom", "pymatching", "stim", "numpy")},
        python=platform.python_version(),
        machine=platform.machine(),
        processor=platform.processor(),
        args=a,
    )


def write(path: str, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=sorted)
        f.write("\n")
