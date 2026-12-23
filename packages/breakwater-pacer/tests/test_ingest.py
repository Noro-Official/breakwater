import json

import pytest
from breakwater_pacer import ingest


def _tree(root):
    st = root / "campaigns" / "state" / "m3" / "m3"
    (st / "blocks").mkdir(parents=True)
    (st / "result.json").write_text(
        json.dumps(
            {
                "decision": "typed advantage present: M4 runs as the fabricate-once study",
                "valid": True,
                "typed_advantage_present": True,
                "comparisons": [
                    {
                        "comparison": "shallow - typed",
                        "decoder": "D0",
                        "diff": 2e-4,
                        "diff_ci95": [1e-4, 3e-4],
                        "ratio": 1.5,
                        "ratio_ci95": [1.2, 1.8],
                    }
                ],
            }
        )
    )
    om = root / "open_model" / "run_local_20261125"
    om.mkdir(parents=True)
    row = lambda c, d, x: {"comparison": c, "decoder": d, "diff": x, "diff_ci95": [x / 2, x * 1.5]}
    (om / "summary.json").write_text(
        json.dumps(
            {
                "parity3_d5_central": {
                    "comparisons": [
                        row("shallow - typed", "D0", 3e-4),
                        row("shallow - typed", "F", 1e-5),
                        row("typed - universal", "D0", 1e-4),
                    ]
                },
                "cnot_d5_central": {"note": "incomplete"},
            }
        )
    )
    b = root / "bench" / "full_test_typed_local_20261125"
    b.mkdir(parents=True)
    sc = {
        "submission": {"removed": 0.3, "lo": 0.2, "hi": 0.4},
        "typed": {"removed": 0.3, "lo": 0.2, "hi": 0.4},
        "shallow": {"removed": 0.1, "lo": 0.0, "hi": 0.2},
    }
    (b / "bench.json").write_text(
        json.dumps(
            {
                "policy": "builtin:typed",
                "tier": "full",
                "split": "test",
                "scenarios": {"cnot_central": {"score": sc}},
                "headline": {"submission": 0.3, "typed": 0.3, "shallow": 0.1},
            }
        )
    )
    h = root / "hal_rise" / "run_local_20261125" / "2444"
    (h / "analysis").mkdir(parents=True)
    (h / "export_log.json").write_text(
        json.dumps(
            [
                {"tag": "a", "ok": True},
                {
                    "tag": "a_refined",
                    "refined_from": "a",
                    "ok": True,
                    "positions_kept": True,
                    "area_before": 76.0,
                    "area_after": 36.6,
                    "hardware_complexity": 1.80,
                    "hardware_complexity_before": 1.75,
                },
            ]
        )
    )
    base = {"radius_in_pitches": 4.0, "code": "[[24,4,4]]", "producer": "EQuS HAL"}
    (h / "analysis" / "hal_rise_sweep.json").write_text(
        json.dumps(
            [
                {**base, "layout": "a", "hardware_complexity": 1.75, "uncorrectable_area_mm2": 76.0},
                {**base, "layout": "a_refined", "hardware_complexity": 1.76, "uncorrectable_area_mm2": 36.6},
            ]
        )
    )
    return root


def test_ingest_builds_every_page(tmp_path):
    out = tmp_path / "out"
    m = ingest.ingest(_tree(tmp_path / "results"), out)
    assert [m[k]["status"] for k in ("campaigns", "open_model", "benchmark", "hal_rise")] == ["ingested"] * 4
    assert m["campaigns"]["m4_form"] == "fabricate" and m["refused"] == []
    assert m["open_model"]["incomplete_configs"] == ["cnot_d5_central"]
    for f in (
        "decision_report.md",
        "campaign_status.md",
        "m3_result.json",
        "open_model_vs_pacer.md",
        "benchmark_results.md",
        "hal_rise_refine.md",
        "ingest_manifest.json",
    ):
        assert (out / f).exists(), f
    assert "M3 result" in (out / "open_model_vs_pacer.md").read_text()
    hal = (out / "hal_rise_refine.md").read_text()
    assert "76.0 → 36.6" in hal and "HAL + refined" in hal


def test_ingest_reports_absent_parts(tmp_path):
    m = ingest.ingest(tmp_path, tmp_path / "out")
    assert all(m[k]["status"] == "absent" for k in ("campaigns", "open_model", "benchmark", "hal_rise"))


def test_ingest_refuses_a_tampered_certified_run(tmp_path):
    pytest.importorskip("stim")
    import copy

    from breakwater_qec import certify
    from breakwater_qec.open_model import study

    run = tmp_path / "results" / "open_model" / "run_1"
    c = copy.deepcopy(study.CONFIGS["cnot_d5_central"])
    c.update(d=3, w=1, events=2, shots=32)
    study.CONFIGS["_ing"] = c
    study.run("_ing", run, 0, 1)
    certify.certify(run, "open_model")
    blk = sorted((run / "_ing" / "blocks").glob("*.json"))[0]
    blk.write_text(blk.read_text().replace('"shots"', '"shots" ', 1))
    m = ingest.ingest(tmp_path / "results", tmp_path / "out")
    assert m["open_model"]["status"] == "refused" and "open_model" in m["refused"]
    assert not (tmp_path / "out" / "open_model_vs_pacer.md").exists()
