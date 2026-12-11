"""WEAK_BURSTS_01 driver, end to end on a tiny synthetic archive (a scaled-down copy of the protocol)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim")

from breakwater_qec.burst_fit import DetectorGrid, inject_stream  # noqa: E402
from breakwater_qec.stim_burst import Burst  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[1] / "research" / "experiments" / "burst_fit" / "weak_bursts.py"


def _wb():
    spec = importlib.util.spec_from_file_location("weak_bursts", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _coords(c):
    return stim.Circuit("\n".join(f"QUBIT_COORDS({q}, 0) {q}" for q in range(c.num_qubits))) + c


def _archive(root: Path, shots=2000, seed=0):
    kw = dict(distance=25, rounds=30)
    noisy = _coords(
        stim.Circuit.generated(
            "repetition_code:memory",
            after_clifford_depolarization=3e-3,
            before_measure_flip_probability=3e-3,
            **kw,
        )
    )
    ideal = _coords(stim.Circuit.generated("repetition_code:memory", **kw))
    g = DetectorGrid.from_circuit(noisy)
    R = g.rounds
    mid = g.xy[len(g.xy) // 2]
    for i, (name, bursts) in enumerate(
        {
            "X/sample_10": [600, 1400],
            "X/sample_50": [900],
            "Z/sample_10": [1100],
            "Z/sample_50": [],
        }.items()
    ):
        d = root / name
        d.mkdir(parents=True)
        (d / "circuit_noisy_si1000.stim").write_text(str(noisy))
        (d / "circuit_ideal.stim").write_text(str(ideal))
        real = noisy.compile_detector_sampler(seed=seed + i).sample(shots)
        bs = [
            Burst(x=float(mid[0]), y=float(mid[1]), onset=float(s * R + 3), length=6.0, tau=60.0, p_depol=0.3)
            for s in bursts
        ]
        ev = np.vstack(list(inject_stream([real], ideal, bs, seed=seed + 10 + i)))
        stim.write_shot_data_file(
            data=ev.astype(bool),
            path=str(d / "detection_events.b8"),
            format="b8",
            num_detectors=noisy.num_detectors,
        )
    return 4  # strong bursts written


def test_weak_bursts_driver_end_to_end(tmp_path, monkeypatch):
    wb = _wb()
    p = json.loads(wb.PROTOCOL_PATH.read_text())
    assert p["id"] == "WEAK_BURSTS_01"
    p["search"].update(window=20, context_after=300, merge_gap=100)
    p["injection"].update(
        shots_per_run=1500,
        bursts_per_run=3,
        tau_rounds=60.0,
        strengths_p_depol=[0.05, 0.3],
        length_spacings=6.0,
    )
    proto = tmp_path / "proto.json"
    proto.write_text(json.dumps(p))
    monkeypatch.setattr(wb, "PROTOCOL_PATH", proto)
    root, out = tmp_path / "archive", tmp_path / "out"
    strong = _archive(root)

    assert wb.main(["run", str(root), "--out", str(out), "--workers", "1"]) == 0
    files = {f.relative_to(out / "passes").as_posix() for f in (out / "passes").rglob("*.json")}
    assert len([f for f in files if f.startswith("data/")]) == 4
    assert len([f for f in files if f.startswith("shift")]) == 12
    assert len([f for f in files if f.startswith("sim/")]) == 4
    assert len([f for f in files if f.startswith("inject/")]) == 8
    before = {f: (out / "passes" / f).stat().st_mtime_ns for f in files}
    assert wb.main(["run", str(root), "--out", str(out), "--workers", "1"]) == 0  # resumable: nothing redone
    assert all((out / "passes" / f).stat().st_mtime_ns == t for f, t in before.items())

    # The written bursts are found in the data pass and broken up by the shift null.
    data = wb._load(out, "data")
    assert sum(r["shots"] for r in data) == 8000
    assert wb._count(data, 6.06) >= strong
    shift = [wb._load(out, f"shift{r}") for r in (1, 2, 3)]
    assert all(wb._count(s, 6.06) < strong for s in shift)

    # Injection: strong bursts are all recovered as broad events; efficiency rises with strength.
    inj = wb._load(out, "inject")
    eff = wb.efficiency(inj, 6.06)
    assert eff[0.3] == 1.0 and eff[0.05] <= eff[0.3]

    assert wb.main(["analyze", str(out)]) == 0
    res = json.loads((out / "result.json").read_text())
    assert res["experiments"] == 4 and res["null_replicas"] == 3
    assert [r["z"] for r in res["Q1_counts"]] == [6.06, 5.5, 5.0, 4.5]
    assert res["Q2_a"]["X"] == 7 and res["Q2_a"]["n"] == 10
    assert "Q2: X/Z split" in (out / "result.md").read_text()
