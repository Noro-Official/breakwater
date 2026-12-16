import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")

from breakwater_qec.hold.sweep import arms, seam_tracks, sweep, t6  # noqa: E402


def test_arms_start_xx_together():
    a = arms(5, 7)
    xx = {k: op.merges[1].rounds[0] for k, op in a.items()}
    assert xx["B"] == xx["C"] == xx["A"] + 7
    assert len(seam_tracks(a["B"])) == 6  # d + 1 new ZZ tracks


@pytest.mark.slow
def test_sweep_report_channel_floor_and_ordering():
    r = sweep(3, holds=(6,), shots=2000, p=1e-3)
    from breakwater_qec.theory.tracks import RecoveryProfile, risk_at

    assert r.floor_wait == pytest.approx(risk_at(RecoveryProfile(t6, "t6"), 4, 3))
    assert r.held[6].block_failures < r.wait[6].block_failures
    assert r.required[1e-3] >= 3
    assert "theory:" in r.table()


def test_t6_profile():
    assert float(t6([0])[0]) == pytest.approx(0.16 * 2.718281828 ** (-2 / 30), rel=1e-6)


def test_sweep_out_records_provenance(tmp_path):
    import json

    from breakwater_qec.cli import main

    out = tmp_path / "s.json"
    assert main(["hold", "sweep", "-d", "3", "--holds", "2", "--shots", "64", "--out", str(out)]) == 0
    prov = json.loads(out.read_text())["provenance"]
    assert prov["command"].startswith("breakwater hold sweep -d 3 --holds 2 ")
    assert "--seed 2026121501" in prov["command"]
    assert prov["seed"] == 2026121501
    assert {"breakwater_qec", "python", "numpy", "stim", "pymatching"} <= set(prov["versions"])
    assert "not PACER V14's simulator" in prov["model"]
