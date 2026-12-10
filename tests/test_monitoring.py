import json
import math

import numpy as np
import pytest

from breakwater_qec import burst_presets as bp
from breakwater_qec import cli
from breakwater_qec import monitoring as mon


@pytest.fixture(scope="module")
def cat():
    rec = mon.synthetic(
        duration_s=2.0,
        bursts=10,
        recovery_s=21e-6,
        peak_excess=0.5,
        length_mm=6.0,
        sensor_fraction=0.6,
        seed=4,
    )
    return rec, mon.find(rec)


def test_finds_bursts_and_recovers_recovery_time(cat):
    rec, c = cat
    assert 8 <= len(c.bursts) <= 10
    assert c.pooled_recovery_s == pytest.approx(21e-6, rel=0.3)
    assert c.quiet_error_rate == pytest.approx(0.02, rel=0.05)
    s = c.summary()
    assert 0.3 < s["peak_excess_affected_median"] < 0.7
    assert s["rate_per_s"] == pytest.approx(len(c.bursts) / rec.duration_s)
    lo, hi = s["rate_ci_per_s"]
    assert lo < s["rate_per_s"] < hi


def test_spatial_and_sensor(cat):
    _, c = cat
    assert c.pitch_mm == pytest.approx(1.0)
    assert all(b.centroid_mm is not None for b in c.bursts)
    assert c.coincident is not None and c.coincident >= 1
    assert c.chance_coincidences < 0.1
    lens = [b.decay_length_mm for b in c.bursts if b.decay_length_mm and math.isfinite(b.decay_length_mm)]
    assert lens and 2 < np.median(lens) < 15


def test_quiet_record_has_no_bursts():
    rng = np.random.default_rng(1)
    rec = mon.MonitoringRecord(rng.random((200_000, 30)) < 0.02, 5.6e-6)
    c = mon.find(rec)
    assert c.bursts == []
    assert c.coincident is None
    assert "bursts | 0" in c.report()


def test_change_mode():
    o = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    e = mon.errors_from_outcomes(o, "change")
    assert e.tolist() == [[0, 0], [0, 0], [1, 1], [0, 0]]
    assert mon.errors_from_outcomes(o, "level").tolist() == o.astype(bool).tolist()
    with pytest.raises(ValueError):
        mon.errors_from_outcomes(o, "other")


def test_preset_and_burst(cat):
    _, c = cat
    p = c.to_preset(name="mine")
    assert p.decay_time_s == pytest.approx(c.pooled_recovery_s)
    assert p.rate_per_s > 0
    b = c.to_burst(cycle_time_s=1e-6, mm_per_unit=1.0, x=2, y=2)
    assert b.tau == pytest.approx(c.pooled_recovery_s / 1e-6)
    f = c.flip_per_cycle(1e-6)
    assert 0 < f < 0.2
    assert b.p_depol == pytest.approx(1.5 * f)


def test_load_roundtrip_and_cli(tmp_path, cat):
    rec, _ = cat
    path = tmp_path / "rec.npz"
    np.savez(path, flips=rec.flips, coords_mm=rec.coords_mm, round_time_s=rec.round_time_s)
    (tmp_path / "muon.txt").write_text("\n".join(f"{t:.9f}" for t in rec.sensor_times_s))
    back = mon.load(path, sensors=tmp_path / "muon.txt")
    assert back.rounds == rec.rounds and back.qubits == rec.qubits
    assert np.allclose(back.sensor_times_s, rec.sensor_times_s, atol=1e-9)
    out = tmp_path / "out"
    assert cli.main(["monitor", str(path), "--sensors", str(tmp_path / "muon.txt"), "--out", str(out)]) == 0
    d = json.loads((out / "catalogue.json").read_text())
    assert d["format"] == "breakwater.monitoring/1"
    assert d["summary"]["bursts"] >= 8
    with pytest.raises(ValueError):
        mon.load(tmp_path / "muon.txt")  # no round time and not a matrix of the right kind


def test_baqis_preset():
    p = bp.PRESETS["baqis_tantalum_2025"]
    assert p.decay_time_s == pytest.approx(21e-6)
    b = bp.to_burst(p, cycle_time_s=1e-6, mm_per_unit=1.0, p_depol=0.05)
    assert b.tau == pytest.approx(21.0)
    assert b.length == pytest.approx(math.sqrt(31 / math.pi))
    with pytest.raises(ValueError, match="no strength"):
        bp.to_burst(p, cycle_time_s=1e-6, mm_per_unit=1.0)
