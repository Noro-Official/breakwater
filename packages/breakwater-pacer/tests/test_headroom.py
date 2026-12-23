"""Headroom check: exact on small models, reproduces the stage-13 study, and retrodicts its null."""

from pathlib import Path

import numpy as np
import pytest
from breakwater_pacer import headroom as hr

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "research"
    / "regeneration"
    / "fixtures"
    / "stage13_information_diagnostic"
)


def test_exact_two_hypothesis_model():
    # Two equally likely events with opposite logical biases; one record whose syndrome is uninformative.
    ll = np.log(np.array([[[0.9, 0.1], [0.1, 0.9]]]))
    r = hr.risks(ll, np.array([0.5, 0.5]))
    assert r["syndrome_only"][0] == pytest.approx(0.5)  # without the event, a coin flip
    assert r["full_event"][0] == pytest.approx(0.1)  # knowing it, the minority class only
    h = hr.headroom(
        {"syndrome_only": np.repeat(r["syndrome_only"], 3), "full_event": np.repeat(r["full_event"], 3)}
    )
    assert h.mean == pytest.approx(0.4)


def test_irrelevant_event_has_zero_headroom():
    ll = np.log(np.array([[[0.8, 0.2], [0.8, 0.2]]] * 5))
    r = hr.risks(ll, np.array([0.3, 0.7]))
    assert np.allclose(r["syndrome_only"], r["full_event"])
    assert hr.check_campaign(hr.headroom(r), 10**6).verdict == "block"


def test_verdicts():
    h = hr.Headroom("full_event", 1e-3, 1e-4, 1.2e-3, 8192, 0.1)
    assert hr.check_campaign(h, 1000).verdict == "block"  # needs about 6,500 records at best
    assert hr.check_campaign(h, 8192).verdict == "go"
    assert hr.check_campaign(h, 8192, discordance=0.0046).verdict == "warn"
    assert hr.check_campaign(None, 10).verdict == "unknown"  # never blocks without a model


def test_stage13_reproduces_and_retrodicts_its_null():
    s = hr.load_stage13(FIXTURE)
    r = hr.stage13_risks(s)
    stored = {
        "syndrome_only": "syndrome_only",
        "full_event": "perfect_full_event",
        "perfect_presence": "perfect_presence",
        "two_witnesses": "two_witnesses",
        "perfect_presence_and_location": "perfect_presence_and_location",
    }
    for mine, theirs in stored.items():
        assert np.max(np.abs(r[mine] - s["stored_risks"][theirs])) < 1e-12
    h = hr.headroom(r)
    assert h.mean == pytest.approx(s["stored_summary"]["perfect_information_headroom"]["mean"], rel=1e-12)
    check = hr.check_campaign(h, 8192, discordance=hr.observed_discordance(s))
    assert check.verdict == "warn" and check.power_realistic < 0.5
    assert s["result"]["primary_effect"]["paired_95_ci"][0] < 0  # and indeed the study saw no resolved gain
