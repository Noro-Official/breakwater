import json
from pathlib import Path

import numpy as np
import pytest
from breakwater_pacer import m3_analysis

PROTO_DIR = Path(m3_analysis.__file__).parent / "protocols"

PROT = json.loads(open(PROTO_DIR / "m3_chain3_d9.json").read())


def _study(tmp_path, effect: float, shots: int = 4096, n=(12, 8, 6), drop=None):
    rng = np.random.default_rng(7)
    strata = np.repeat([0, 1, 2], n)
    ev = tmp_path / "events.npz"
    np.savez(ev, stratum=strata, pool_counts=np.array([300, 900, 4800]), u_onset=rng.random(len(strata)))
    (tmp_path / "quiet.json").write_text(json.dumps({m: {"fails": 40, "shots": 1 << 20} for m in ("Z", "X")}))
    base = {0: 0.02, 1: 0.006, 2: 0.0015}
    mult = {"typed": 1.0, "shallow": 1.0 + effect, "memory": 1.0 + effect / 2, "universal": 0.5}
    bd = tmp_path / "blocks"
    bd.mkdir()
    for basis in ("Z", "X"):
        rows = []
        for e, h in enumerate(strata):
            for arm, m in mult.items():
                if drop == (arm, e, basis):
                    continue
                p = min(0.5, base[h] * m)
                a = rng.random(shots) < p
                b = a & (rng.random(shots) < 0.8)
                hist = {}
                for dec, w in (("D0", a), ("F", b)):
                    k = int(w.sum())
                    par = int(rng.binomial(k, 0.3)) if basis == "Z" else 0
                    hist[dec] = [shots - k, k - par, 0, par]
                joint = {
                    "D0|F": [
                        int((~a & ~b).sum()),
                        int((a & ~b).sum()),
                        int((~a & b).sum()),
                        int((a & b).sum()),
                    ]
                }
                rows.append(
                    {
                        "arm": arm,
                        "e": e,
                        "mode": basis,
                        "shots": shots,
                        "onset": 3,
                        "hist": hist,
                        "joint": joint,
                        "sec": 1.0,
                    }
                )
        (bd / f"{basis}_0000.json").write_text(json.dumps({"rows": rows}))
    return ev, tmp_path / "quiet.json", bd


def _small(prot):
    q = json.loads(json.dumps(prot))
    q["analysis"]["bootstrap"]["n_boot"] = 400
    return q


def test_clear_typed_advantage_runs_m4_as_fabricate_once(tmp_path):
    ev, quiet, bd = _study(tmp_path, effect=2.0)
    r = m3_analysis.analyze(_small(PROT), ev, quiet, bd)
    assert r["valid"] and r["typed_advantage_present"]
    assert r["decision"].startswith("typed advantage present")
    p = r["comparisons"][0]
    assert p["primary"] and p["comparison"] == "shallow - typed" and p["deployable"]
    assert p["ratio"] == pytest.approx(3.0, rel=0.25)
    assert not r["comparisons"][2]["deployable"]  # F is an oracle decoder
    assert "| shallow - typed |" in m3_analysis.report_markdown(r)
    assert {d["resampling"] for d in r["decoder_comparisons"]} == {"paired"}
    assert all(d["diff"] > 0 for d in r["decoder_comparisons"])


def test_no_effect_is_not_an_advantage(tmp_path):
    ev, quiet, bd = _study(tmp_path, effect=0.0)
    r = m3_analysis.analyze(_small(PROT), ev, quiet, bd)
    assert r["valid"] and not r["typed_advantage_present"]
    assert "sensing study" in r["decision"]


def test_missing_task_invalidates_the_study(tmp_path):
    ev, quiet, bd = _study(tmp_path, effect=2.0, drop=("typed", 3, "X"))
    r = m3_analysis.analyze(_small(PROT), ev, quiet, bd)
    assert not r["valid"] and r["decision"].startswith("not evaluated")
    assert any("events missing" in f for f in r["failures"])


def test_pilot_cost_projection(tmp_path):
    _ev, _q, bd = _study(tmp_path, effect=1.0)
    c = m3_analysis.pilot_cost(PROT, bd, workers=2)
    assert c["seconds_per_task"] == pytest.approx(1.0)
    assert c["study_tasks"] == 2400 * 4 * 2 and c["wall_hours"] == pytest.approx(19200 / 3600 / 2)


def _m4(tmp_path, typed_mult, programs):
    from breakwater_pacer import m4_analysis  # noqa: F401

    q = json.loads(open(PROTO_DIR / "m4_fabricate_once.json").read())
    q["analysis"]["bootstrap"]["n_boot"] = 400
    q["programs"] = programs
    rng = np.random.default_rng(3)
    strata = np.repeat([0, 1, 2], [10, 8, 6])
    tmp_path.mkdir(parents=True, exist_ok=True)
    ev = tmp_path / "events.npz"
    np.savez(ev, stratum=strata, pool_counts=np.array([300, 900, 4800]))
    quiet, blocks = {}, {}
    for prog in programs:
        d = tmp_path / prog
        (d / "blocks").mkdir(parents=True)
        (d / "quiet.json").write_text(json.dumps({m: {"fails": 30, "shots": 1 << 20} for m in ("Z", "X")}))
        mult = {"typed": typed_mult[prog], "shallow": 3.0, "memory": 2.0, "universal": 0.5}
        for basis in ("Z", "X"):
            rows = []
            for e, h in enumerate(strata):
                for arm, m in mult.items():
                    k = int(rng.binomial(4096, min(0.5, [0.02, 0.006, 0.0015][h] * m)))
                    rows.append(
                        {
                            "arm": arm,
                            "e": e,
                            "mode": basis,
                            "shots": 4096,
                            "hist": {"D0": [4096 - k, k, 0, 0]},
                            "sec": 1.0,
                        }
                    )
            (d / "blocks" / f"{basis}.json").write_text(json.dumps({"rows": rows}))
        quiet[prog], blocks[prog] = d / "quiet.json", d / "blocks"
    return q, ev, quiet, blocks


def test_fabricate_once_certificate_passes_and_fails(tmp_path):
    from breakwater_pacer import m4_analysis

    q, ev, quiet, blocks = _m4(tmp_path / "a", {"m3": 1.0, "reversed": 1.0}, ["m3", "reversed"])
    r = m4_analysis.certificate(q, ev, quiet, blocks)
    assert r["valid"] and r["certificate"] == "passes" and len(r["comparisons"]) == 4
    assert all(x["share"] == pytest.approx(2 / 3, abs=0.2) for x in r["retained_universal_benefit"])
    q, ev, quiet, blocks = _m4(tmp_path / "b", {"m3": 1.0, "reversed": 4.0}, ["m3", "reversed"])
    r = m4_analysis.certificate(q, ev, quiet, blocks)
    assert r["certificate"] == "fails"
    assert {x["program"] for x in r["comparisons"] if not x["passes"]} == {"reversed"}


def test_sensing_curve_and_requirement(tmp_path):
    from breakwater_pacer import m4_analysis

    q = json.loads(open(PROTO_DIR / "m4_sensing.json").read())
    q["analysis"]["bootstrap"]["n_boot"] = 400
    rng = np.random.default_rng(5)
    strata = np.repeat([0, 1, 2], [12, 8, 6])
    ev = tmp_path / "events.npz"
    np.savez(ev, stratum=strata, pool_counts=np.array([300, 900, 4800]))
    (tmp_path / "quiet.json").write_text(json.dumps({m: {"fails": 30, "shots": 1 << 20} for m in ("Z", "X")}))
    mult = {"D0": 2.0, "F": 1.0, "Fest_0.5": 1.05, "Fest_1.15": 1.2, "Fest_2.3": 1.7, "Fest_4.6": 1.98}
    (tmp_path / "blocks").mkdir()
    for basis in ("Z", "X"):
        rows = []
        for e, h in enumerate(strata):
            for arm in q["arms"]:
                hist = {}
                for dec, m in mult.items():
                    k = int(rng.binomial(4096, [0.03, 0.01, 0.003][h] * m))
                    hist[dec] = [4096 - k, k, 0, 0]
                rows.append({"arm": arm, "e": e, "mode": basis, "shots": 4096, "hist": hist, "sec": 1.0})
        (tmp_path / "blocks" / f"{basis}.json").write_text(json.dumps({"rows": rows}))
    r = m4_analysis.sensing(q, ev, tmp_path / "quiet.json", tmp_path / "blocks")
    assert r["valid"]
    c = r["curves"]["typed"]
    shares = [p["share_of_oracle_gain"] for p in c["points"]]
    assert shares == sorted(shares, reverse=True) and shares[0] > 0.8 and shares[-1] < 0.2
    assert c["largest_sigma_keeping_half"] in (1.15, 2.3)


def test_program_phases():
    from breakwater_pacer.chain_campaign import PROGRAMS, merge_windows_of, program_phases

    s = PROT["schedule"]
    assert program_phases(9, s, "m3") == [None] * 12 + [0] * 9 + [None] * 9 + [1] * 9 + [None] * 12
    w = {p: merge_windows_of(program_phases(9, s, p)) for p in PROGRAMS}
    assert w["reversed"] == {1: (12, 21), 0: (30, 39)}
    assert w["back_to_back"][1][0] - w["back_to_back"][0][1] == 1
    assert w["long_merges"][0] == (12, 30)
    for p in PROGRAMS:  # every program merges each interface once and starts and ends separate
        ph = program_phases(9, s, p)
        assert ph[0] is None and ph[-1] is None and set(merge_windows_of(ph)) == {0, 1}


def test_protocols_are_consistent():
    m4f = json.loads(open(PROTO_DIR / "m4_fabricate_once.json").read())
    m4s = json.loads(open(PROTO_DIR / "m4_sensing.json").read())
    assert m4f["layouts"]["typed_w"] == PROT["layouts"]["typed_w"] and m4f["d"] == PROT["d"]
    assert m4f["schedule"] == PROT["schedule"] and m4f["events"]["pool_seed"] != PROT["events"]["pool_seed"]
    assert set(m4s["arms"]) <= set(PROT["arms"])
    assert PROT["amendments"][0]["before_any_trajectory"] is True
