"""Tests of the pre-registered follow-ups (no simulator, no network)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from breakwater_qec.hold import confirm as hc
from breakwater_qec.hold import followup as hf


def _fetch(raw: bytes, status: str = "ahead", date: str = "2026-12-12T00:00:00Z"):
    def fetch(url: str) -> bytes:
        if url.startswith("https://raw.githubusercontent.com/"):
            return raw
        if "/compare/" in url:
            return json.dumps({"status": status}).encode()
        return json.dumps({"sha": "c" * 40, "commit": {"committer": {"date": date}}}).encode()

    return fetch


def _all_seeds(p: dict) -> list[int]:
    s = [x["seed"] for v in p["impacts"]["pools"].values() for x in v]
    s += [p["logical_sampling"]["trajectory_seed_base"], p["analysis"]["bootstrap_seed"]]
    if "trigger" in p:
        s += [p["trigger"]["calibration"]["seed_base"], p["burst_model"]["onset"]["seed"]]
    return s


def test_protocols_are_well_formed_and_registrable():
    on, tr = hf.protocol("onset"), hf.protocol("trigger")
    assert on["circuit"]["distances"] == [9, 11, 13, 15]
    assert on["burst_model"]["convention"] == "onset"
    assert tr["circuit"]["distances"] == [9, 11]
    assert tr["burst_model"]["convention"] == "plateau"
    assert tr["impacts"]["events_per_distance"] == 256
    for p in (on, tr):
        assert "PENDING" not in json.dumps(p)
        assert set(p["logical_sampling"]["shots_per_impact_basis_schedule"]) == {
            str(d) for d in p["circuit"]["distances"]
        }


def test_onset_study_reuses_mb_impacts_exactly():
    mb = json.loads((hf.resources.files("breakwater_qec.hold") / "data" / "P4_MB_FREEZE.json").read_text())
    assert hf.protocol("onset")["impacts"]["pools"] == mb["selection"]["pools"]


def test_new_seeds_are_fresh():
    on, tr = hf.protocol("onset"), hf.protocol("trigger")
    used = [x["seed"] for v in hc.protocol()["selection"]["pools"].values() for x in v]
    used += [
        hc.protocol()["logical_sampling"]["trajectory_seed_base"],
        hc.protocol()["analysis"]["bootstrap_seed"],
    ]
    new_on = [on["logical_sampling"]["trajectory_seed_base"], on["analysis"]["bootstrap_seed"]]
    new = new_on + _all_seeds(tr)
    assert len(set(new)) == len(new)
    assert not set(new) & set(used)


def test_registration_checks_bytes_and_main():
    for study in hf.STUDIES:
        raw = hf.protocol_bytes(study)
        reg = hf.check_registration(study, "abc", fetch=_fetch(raw))
        assert reg["protocol_sha256"] == hf.protocol_sha256(study)
        with pytest.raises(hf.NotRegistered, match="differs"):
            hf.check_registration(study, "abc", fetch=_fetch(raw + b" "))
        with pytest.raises(hf.NotRegistered, match="not on main"):
            hf.check_registration(study, "abc", fetch=_fetch(raw, status="diverged"))


def test_onsets_are_deterministic_and_span_the_gate():
    p = hf.protocol("trigger")
    a, b = hf.onsets(p, 9, 10, 256), hf.onsets(p, 9, 10, 256)
    assert (a == b).all()
    assert a.min() >= 0 and a.max() <= 18
    assert len(set(a.tolist())) == 19
    assert not np.array_equal(a, hf.onsets(p, 11, 12, 256)[:256])


def test_crossing_and_trend():
    x = np.asarray([9.0, 11.0, 13.0, 15.0])
    assert hf._crossing(x, np.asarray([0.4, 0.2, -0.2, -1.0])) == pytest.approx(12.0)
    assert np.isnan(hf._crossing(x, np.asarray([-0.1, -0.2, -0.3, -0.4])))
    rng = np.random.default_rng(0)
    num = {d: rng.poisson(100 * np.exp(-0.6 * (d - 9)), 64).astype(float) for d in (9, 11, 13, 15)}
    den = {d: rng.poisson(100, 64).astype(float) for d in (9, 11, 13, 15)}
    t = hf.log_ratio_slope([9, 11, 13, 15], num, den, 2000, 1)
    assert t["label"] == "GROWS"
    assert t["slope"] == pytest.approx(-0.6, abs=0.1)


def _rows(rng, k, base, hold, fired_frac=0.0, hold_fired=0, base_nf=None):
    rows = []
    for i in range(k):
        r = {"impact": i, "onset": int(i % 19)}
        for b in ("Z", "X"):
            nb, nh = int(rng.poisson(base)), int(rng.poisson(hold))
            r[f"{b}_base"] = {
                "D0C": nb,
                "fired": int(fired_frac * 100),
                "D0C_fired": 0,
                "D0C_not_fired": nb if base_nf is None else int(rng.poisson(base_nf)),
            }
            r[f"{b}_hold50"] = {
                "D0C": nh,
                "fired": int(fired_frac * 100),
                "D0C_fired": int(rng.poisson(hold_fired)),
                "D0C_not_fired": nh,
            }
        rows.append(r)
    return rows


def test_onset_analysis_labels_survival_and_boundary():
    p = hf.protocol("onset")
    p["analysis"]["bootstrap_replicates"] = 2000
    rng = np.random.default_rng(3)
    grows = {d: _rows(rng, 64, 50, 50 * np.exp(-0.8 * (d - 9))) for d in (9, 11, 13, 15)}
    r = hf.analyze_onset(grows, p)
    assert r["outcome"] == "SURVIVES"
    assert r["benefit_at_and_above_distance"] in (9, 11)
    flat = {d: _rows(rng, 64, 50, 60) for d in (9, 11, 13, 15)}
    r = hf.analyze_onset(flat, p)
    assert r["outcome"] == "BOUNDARY"
    assert r["benefit_at_and_above_distance"] is None
    few = {d: _rows(rng, 64, 50 if d < 13 else 0.05, 10) for d in (9, 11, 13, 15)}
    r = hf.analyze_onset(few, p)
    assert r["per_distance"][15]["label"] == "TOO_FEW_FAILURES"
    assert r["trend"]["label"] == "UNRESOLVED"


def test_trigger_analysis_retained_fraction():
    p = hf.protocol("trigger")
    p["analysis"]["bootstrap_replicates"] = 2000
    rng = np.random.default_rng(5)
    cal = {
        b: {"threshold": 38, "quiet_false_trigger_per_gate": 0.009, "decision_round": 16} for b in ("Z", "X")
    }
    # standard 40, always-hold 10, triggered = 8 (held, fired) + 30 (standard, not fired) = 38 -> keeps ~7%
    rows = {9: _rows(rng, 256, 40, 10, 0.06, hold_fired=8, base_nf=30)}
    r = hf.analyze_trigger(rows, p, {9: cal})["per_distance"][9]
    assert r["always_hold_over_standard"]["label"] == "BENEFIT"
    assert r["benefit_retained"]["label"] == "KEEPS_LESS_THAN_HALF"
    assert set(r["by_onset"]) == {"onset_at_or_before_decision", "onset_after_decision"}
    none = {9: _rows(rng, 256, 40, 40, 0.06, hold_fired=8, base_nf=30)}
    r = hf.analyze_trigger(none, p, {9: cal})["per_distance"][9]
    assert r["benefit_retained"]["label"] == "NO_ALWAYS_HOLD_BENEFIT"
