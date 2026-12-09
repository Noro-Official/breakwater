import json
from pathlib import Path

import numpy as np
import pytest

from breakwater_qec.byod import Replay, score
from breakwater_qec.cli import main


def _fixture(root):
    meta = dict(
        basis=["X", "Z"],
        bitorder="little",
        detectors=3,
        observables=2,
        profiles=["new arbitrary profile"],
        onset=["early", "late", "delayed"],
        arms=["background only", "earlier layout", "newer layout"],
        axes=["event", "profile", "onset block", "arm", "shot", "packed byte"],
    )
    shape = (6, 1, 3, 3, 4, 5)
    rng = np.random.default_rng(5)
    bits = {b: rng.integers(0, 2, shape, dtype=np.uint8) for b in "XZ"}
    (root / "format.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez_compressed(
        root / "records.npz", **{b: np.packbits(v, axis=-1, bitorder="little") for b, v in bits.items()}
    )
    return bits


def test_detector_only_cli_round_trip(tmp_path, capsys):
    raw = _fixture(tmp_path)
    inputs, preds = tmp_path / "inputs.npz", tmp_path / "smoke.npz"
    assert main(["bench", "byod-inspect", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["independent_events"] == 6
    assert main(["bench", "byod-export", str(tmp_path), str(inputs)]) == 0
    replay = Replay(tmp_path)
    with np.load(inputs, allow_pickle=False) as z:
        assert set(z.files) == {"X", "Z", "observables", "dataset_id"}
        for b in ("X", "Z"):
            np.testing.assert_array_equal(z[b], raw[b].reshape(-1, 5)[replay.perm[b], :3])
    assert main(["bench", "byod-smoke", str(inputs), str(preds)]) == 0
    assert main(["bench", "byod-score", str(tmp_path), str(preds), "--bootstrap", "200"]) == 0
    report = json.loads(capsys.readouterr().out)
    for row in report["rates"]:
        assert row["accepted"] == row["records"] and row["undecoded"] == 0
        p = row["accepted_failures"] / row["records"]
        assert row["failure_identification_interval"] == [p, p]


def test_abstentions_and_matched_comparator(tmp_path):
    raw = _fixture(tmp_path)
    replay = Replay(tmp_path)
    out = {"dataset_id": replay.dataset_id}
    other = {"dataset_id": replay.dataset_id}
    for b in ("X", "Z"):
        ix = replay.perm[b]
        t = raw[b].reshape(-1, 5)[ix, 3:]
        out[b + "_pred"] = t
        other[b + "_pred"] = t ^ 1
        accept = np.ones(replay.shape, dtype=bool)
        accept[:, :, :, 2, :] = False
        out[b + "_accept"] = accept.ravel()[ix]
        out[b + "_trigger"] = np.asarray(raw[b][..., 0].ravel()[ix], dtype=bool)
    one, two = tmp_path / "one.npz", tmp_path / "two.npz"
    np.savez_compressed(one, **out)
    np.savez_compressed(two, **other)
    result = score(replay, one, two, reps=300)
    for row in result["rates"]:
        assert row["accepted_failures"] == 0
        assert row["reference"]["failure_identification_interval"] == [1, 1]
        assert 0 <= row["trigger_rate"] <= 1
        assert row["failure_identification_interval"] == ([0, 1] if row["arm"] == "newer layout" else [0, 0])
    for row in result["contrasts"]:
        if row["kind"] == "newer minus earlier":
            assert row["simultaneous_95_enclosure"] == [0, 1]
        else:
            assert row["identification_interval"] == ([-1, 0] if row["arm"] == "newer layout" else [-1, -1])
    assert result == score(replay, one, two, reps=300)


def test_wrong_alignment_and_nonbinary_prediction_rejected(tmp_path):
    _fixture(tmp_path)
    replay = Replay(tmp_path)
    n = replay.describe()["rows_per_basis"]
    out = tmp_path / "wrong.npz"
    pred = np.zeros((n, replay.observables), dtype=np.uint8)
    np.savez_compressed(out, dataset_id="other replay", X_pred=pred, Z_pred=pred)
    with pytest.raises(ValueError, match="dataset_id"):
        score(replay, out, reps=200)
    pred[-1, 0] = 2
    np.savez_compressed(out, dataset_id=replay.dataset_id, X_pred=pred, Z_pred=pred)
    with pytest.raises(ValueError, match="binary"):
        score(replay, out, reps=200)


def test_packaged_mitten_fixture_integrity():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "byod" / "mitten_persistent_v1"
    replay = Replay(path)
    assert replay.shape == (56, 3, 2, 3, 8)
    assert replay.records_sha256 == "f17302e1deaa9795da2be1c79560fd58bb241dc1417cbeda164bf41ab82035d1"
    assert replay.detectors == 960 and replay.observables == 60


def test_seeded_leaderboard_refuses_to_rank_partials(tmp_path, capsys):
    _fixture(tmp_path)
    replay = Replay(tmp_path)
    seed = 12
    selected = sorted(np.random.default_rng(seed).choice(replay.shape[0], 3, replace=False).tolist())

    def rows(unknown, failures):
        return [
            dict(
                event=e,
                expected_per_profile_arm=24,
                accepted_failures=[[0, failures, failures]],
                unknown=[[0, unknown, unknown]],
            )
            for e in selected
        ]

    data = dict(
        schema="breakwater-byod-seeded-raw-v1",
        dataset_id=replay.dataset_id,
        records_sha256=replay.records_sha256,
        public_seed=seed,
        selected_events=selected,
        events_total=replay.shape[0],
        records_per_event=72,
        profiles=replay.meta["profiles"],
        method_results={"partial": rows(23, 0), "baseline": rows(0, 3), "other": rows(0, 5)},
    )
    (tmp_path / "seeded_baselines.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["bench", "byod-leaderboard", str(tmp_path)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["untested_full_fixture_records_n"] == 216
    assert [row["rank"] for row in r["rows"]] == [1, 2, None]
    assert r["rows"][2]["status"] == "partial_unranked"
    assert r["rows"][2]["scoped"]["burst"]["identification_interval"] == [0, 23 / 24]
    assert not any(row["full_fixture_rank_eligible"] for row in r["rows"])


def test_full_fixture_leaderboard_reports_full_eligibility(tmp_path, capsys):
    _fixture(tmp_path)
    replay = Replay(tmp_path)
    n = replay.shape[0]
    count = 2 * replay.shape[2] * replay.shape[-1]
    data = dict(
        schema="breakwater-byod-seeded-raw-v1",
        dataset_id=replay.dataset_id,
        records_sha256=replay.records_sha256,
        public_seed=20261208,
        selected_events=list(range(n)),
        events_total=n,
        records_per_event=3 * count,
        profiles=replay.meta["profiles"],
        method_results={
            "full": [
                dict(
                    event=e,
                    accepted_failures=[[0, 1, 2]],
                    unknown=[[0, 0, 0]],
                    expected_per_profile_arm=count,
                )
                for e in range(n)
            ]
        },
    )
    (tmp_path / "seeded_baselines.json").write_text(json.dumps(data), encoding="utf-8")
    assert main(["bench", "byod-leaderboard", str(tmp_path)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "synthetic_public_full_fixture"
    assert r["untested_full_fixture_records_n"] == 0 and r["rows"][0]["full_fixture_rank_eligible"]
