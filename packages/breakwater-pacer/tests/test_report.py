import json

from breakwater_pacer.report import build


def _m3(tmp_path, present: bool, hi: float):
    d = tmp_path / "m3" / "m3"
    d.mkdir(parents=True)
    d.joinpath("result.json").write_text(
        json.dumps(
            {
                "valid": True,
                "typed_advantage_present": present,
                "decision": "typed advantage present: M4 runs as the fabricate-once study"
                if present
                else "unresolved: ...",
                "comparisons": [{"diff": 1e-4, "diff_ci95": [5e-5 if present else -1e-5, hi]}],
            }
        )
    )


def test_pending_m3_keeps_the_recommendation_provisional():
    r = build()
    assert r.recommendation.startswith("Provisional")
    assert {f.status for f in r.findings if f.claim.startswith("Typed lower than")} == {"supported"}
    assert any(f.claim.startswith("Five-round") and f.status == "not supported" for f in r.findings)


def test_supported_m3_and_passing_certificate_recommend_fabrication(tmp_path):
    _m3(tmp_path, True, 2e-4)
    (tmp_path / "fabricate").mkdir()
    (tmp_path / "fabricate" / "result.json").write_text(
        json.dumps({"certificate": "passes", "conditional_on": "PACER parameters"})
    )
    r = build(runs=tmp_path)
    assert r.recommendation.startswith("In simulation, the typed layout is the candidate to fabricate")
    assert "validate them before committing a fabrication run" in r.recommendation
    assert any(b.startswith("Validation status") for b in r.basis)


def test_unresolved_m3_moves_effort_to_sensing(tmp_path):
    _m3(tmp_path, False, 2e-4)
    r = build(runs=tmp_path)
    assert "do not generalise" in r.recommendation and "sensing" in r.recommendation
    assert "| Typed advantage on a second operation (M3) | unresolved |" in r.to_markdown()
