import json
from pathlib import Path

from breakwater_pacer import model_comparison as mc

MAP = json.loads((Path(__file__).resolve().parents[3] / "docs/results/robustness_map.json").read_text())


def test_verdicts():
    pos, neg, zero_pos, zero_neg = (1.0, (0.5, 1.5)), (-1.0, (-1.5, -0.5)), (0.1, (-1, 1)), (-0.1, (-1, 1))
    assert mc.verdict(pos, pos) == "agree"
    assert mc.verdict(pos, neg) == "disagree"
    assert mc.verdict(pos, zero_pos) == "same direction, one unresolved"
    assert mc.verdict(zero_neg, pos) == "opposite point, one unresolved"
    assert mc.verdict(zero_pos, zero_neg) == "unresolved in both"


def test_every_map_pairing_resolves_to_a_cell():
    for p in mc.PAIRS:
        if p.pacer == "m3":
            continue
        axis, value = p.pacer
        assert mc._pacer_cell(MAP, axis, value, "shallow", "D0") is not None, p


def test_sign_convention_for_universal():
    s = {
        "cnot_d5_central": {
            "comparisons": [
                {"comparison": "typed - universal", "decoder": "D0", "diff": 2e-4, "diff_ci95": [1e-4, 3e-4]}
            ]
        }
    }
    row = [
        r
        for r in mc.compare(s, MAP)
        if r["config"] == "cnot_d5_central" and r["comparison"].startswith("universal")
    ][0]
    assert row["open"][0] < 0 and row["open"][1][1] < 0  # universal - typed: universal lower
    m3 = {
        "comparisons": [
            {"comparison": "shallow - typed", "decoder": "D0", "diff": 1e-4, "diff_ci95": [5e-5, 2e-4]}
        ]
    }
    s2 = {
        "parity3_d5_central": {
            "comparisons": [
                {"comparison": "shallow - typed", "decoder": "D0", "diff": 2e-4, "diff_ci95": [1e-4, 3e-4]}
            ]
        }
    }
    r = [
        x
        for x in mc.compare(s2, MAP, m3)
        if x["config"] == "parity3_d5_central" and x["comparison"].endswith("D0")
    ][0]
    assert r["verdict"] == "agree" and r["pacer_source"] == "M3 result"
    assert "| parity3_d5_central |" in mc.markdown(mc.compare(s2, MAP, m3))
