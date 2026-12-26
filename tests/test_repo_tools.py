"""The leaderboard, the reproduction script and the real-data script."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")
ROOT = Path(__file__).resolve().parents[1]


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def board():
    return module("leaderboard/leaderboard.py")


def test_leaderboard_predictions_survive_the_file_format(board, tmp_path):
    guess = np.random.default_rng(1).random(board.TASKS["tasks"]["surface_d5"]["test"]) < 0.3
    np.packbits(guess, bitorder="little").tofile(tmp_path / "surface_d5.b8")
    assert (board.read(tmp_path, "surface_d5") == guess).all()


def test_leaderboard_example_decodes_the_public_shots(board):
    make = board.factory(ROOT / "leaderboard/entries/pymatching-correlated/decoder.py")
    guess, _, data = board.decode(make, "surface_d5", "dev")
    wrong = guess != data["answers"]
    assert data["burst"].mean() == 0.5
    assert wrong[~data["burst"]].mean() < 0.002 < wrong[data["burst"]].mean() < 0.2


def test_leaderboard_never_publishes_the_test_answers(board):
    for task in board.TASKS["tasks"]:
        assert set(np.load(ROOT / "leaderboard/tasks" / task / "test.npz").files) == {"events"}
    assert not list((ROOT / "leaderboard").rglob("*answers*"))


def test_incomplete_leaderboard_entry_is_refused(board, tmp_path):
    (tmp_path / "entry.json").write_text(json.dumps(dict(name="x", authors="y", method="z", link="")))
    with pytest.raises(SystemExit, match="predictions"):
        board.check(tmp_path)


def test_reproduction_tolerates_chance_but_not_a_worse_decoder():
    r = module("scripts/reproduce.py")
    assert r.agree(0.015, 60_000, 5_500, 360_000)
    assert not r.agree(0.015, 60_000, 6_300, 360_000)
    assert all(ok for *_, ok in [*r.controller(), *r.willow()])


def test_real_data_script_on_a_made_up_archive(tmp_path, monkeypatch, capsys):
    import stim

    g = module("benchmarks/google_2022.py")
    folder = tmp_path / "data" / "surface_code_bX_d3_r25_center_3_5"
    folder.mkdir(parents=True)
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=25,
        after_clifford_depolarization=0.004,
        before_measure_flip_probability=0.01,
    )
    det, obs = c.compile_detector_sampler(seed=1).sample(6000, separate_observables=True)
    c.to_file(folder / "circuit_noisy.stim")
    stim.write_shot_data_file(
        data=det, path=folder / "detection_events.b8", format="b8", num_detectors=c.num_detectors
    )
    stim.write_shot_data_file(
        data=obs, path=folder / "obs_flips_actual.01", format="01", num_observables=c.num_observables
    )
    monkeypatch.setattr(sys, "argv", ["x", "--root", str(tmp_path / "data"), "--out", str(tmp_path / "out")])
    g.main()
    r = json.loads((tmp_path / "out" / "result.json").read_text())
    assert r["scored"] == 3000 and r["verdict"] == "no resolved difference"


def test_missing_core_is_reported(monkeypatch):
    import stim

    import breakwater_qec as bw
    from breakwater_qec.evidence import Evidence

    monkeypatch.setattr(Evidence, "build", classmethod(lambda cls, model, count: None))
    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=3, rounds=3, before_measure_flip_probability=0.01
    )
    with pytest.warns(RuntimeWarning, match="compiled core is missing"):
        bw.BurstAwareDecoder(c)


def test_leaderboard_loads_a_decoder_with_dataclasses(board, tmp_path):
    (tmp_path / "mine.py").write_text(
        "from __future__ import annotations\nfrom dataclasses import dataclass\n\n\n"
        "@dataclass\nclass Mine:\n    circuit: object\n\n\ndef make_decoder(circuit):\n    return Mine(circuit)\n"
    )
    assert board.factory(tmp_path / "mine.py")("c").circuit == "c"
