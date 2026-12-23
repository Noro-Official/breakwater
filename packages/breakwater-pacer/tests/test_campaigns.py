import json

import pytest
from breakwater_pacer import campaigns


def test_status_counts_blocks_and_reports_the_unlocked_form(tmp_path):
    d = tmp_path / "m3" / "m3" / "blocks"
    d.mkdir(parents=True)
    for i in range(3):
        (d / f"Z_{i:04d}.json").write_text(json.dumps({"rows": [{"sec": 2.0}] * 16}))
    rep = campaigns.status(tmp_path)
    m3 = next(r for r in rep["runs"] if r["run"] == "m3")
    assert m3["blocks_done"] == 3 and m3["blocks_total"] == 1200
    assert m3["cpu_hours_left"] == pytest.approx(1197 * 2.0 * 4 * 4 / 3600)
    assert rep["m4_form_unlocked"] is None
    (tmp_path / "m3" / "m3" / "result.json").write_text(
        json.dumps({"decision": "unresolved: M4 is replaced by the sensing study"})
    )
    assert campaigns.status(tmp_path)["m4_form_unlocked"] == "sensing"
    assert "M4 form unlocked: sensing" in campaigns.status_text(campaigns.status(tmp_path))


def test_m4_refuses_before_m3_and_refuses_the_other_form(tmp_path):
    with pytest.raises(SystemExit, match="M3 has no result"):
        campaigns.step_blocks(None, tmp_path, "fabricate", "m3", False, 1, 0)
    (tmp_path / "m3" / "m3").mkdir(parents=True)
    (tmp_path / "m3" / "m3" / "result.json").write_text(
        json.dumps({"decision": "typed advantage present: M4 runs as the fabricate-once study"})
    )
    with pytest.raises(SystemExit, match="Only the fabricate form"):
        campaigns.step_blocks(None, tmp_path, "sensing", "m3", False, 1, 0)


def test_protocols_ship_with_the_package():
    assert campaigns.M3["name"] == "m3_chain3_d9"
    assert campaigns.load("fabricate")["programs"][0] == "m3"
