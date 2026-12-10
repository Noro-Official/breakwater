import json

import numpy as np
import pytest

from breakwater_qec import cli
from breakwater_qec.hold import decoders as hd
from breakwater_qec.hold.own_data import ReplayConfig

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

CFG = ReplayConfig(distance=3, hold=6, shots=200)


class Majority:
    """A user decoder (factory style): predicts no logical flip, ever."""

    def __init__(self, dem):
        self.n = dem.num_observables

    def decode_batch(self, det):
        return np.zeros((len(det), self.n), bool)


def make_majority(dem):
    return Majority(dem)


def test_dem_matrices_merge_identical_columns():
    dem = stim.DetectorErrorModel(
        """
        error(0.1) D0 D1
        error(0.2) D1 L0
        error(0.05) D0 D1
        error(0.3) D2 D2
        """
    )
    H, L, p = hd.dem_matrices(dem)
    cols = {(tuple(np.flatnonzero(H[:, j])), tuple(np.flatnonzero(L[:, j]))): p[j] for j in range(H.shape[1])}
    assert cols == {((0, 1), ()): pytest.approx(0.1 * 0.95 + 0.05 * 0.9), ((1,), (0,)): pytest.approx(0.2)}


def test_compare_builtin_and_user_decoders():
    r = hd.compare(["D0", "F", make_majority], bursts=[(5, 0.1), (5, 0.12)], config=CFG)
    names = [d["name"] for d in r.decoders]
    assert names[0] == "D0" and names[1] == "F"
    assert [d["deployable"] for d in r.decoders] == [True, False, True]
    s = r.summary
    # a decoder that never predicts a flip fails far more often than matching
    assert s[names[2]]["standard"] > s["D0"]["standard"]
    assert s["F"]["standard"] <= s["D0"]["standard"] * 1.2
    for n in names:
        assert len(r.failures[n]["standard"]) == 2 and len(r.failures[n]["held"]) == 2
    assert "(oracle)" in r.report()
    json.dumps(r.to_dict(), default=float)


def test_import_path_decoder():
    d = hd.resolve("tests.test_hold_decoders:make_majority")
    assert d.sees == "quiet"


def test_bposd_builtin():
    pytest.importorskip("ldpc")
    r = hd.compare(["D0", "BPOSD"], bursts=[(5, 0.1)], config=CFG)
    assert r.summary["BPOSD"]["standard"] >= 0


def test_compare_needs_bursts_and_distinct_names():
    with pytest.raises(ValueError):
        hd.compare(["D0"], config=CFG)
    with pytest.raises(ValueError):
        hd.compare(["D0", "D0"], bursts=[(5, 0.1)], config=CFG)


def test_cli_decoders(capsys, tmp_path):
    out = tmp_path / "dec.json"
    assert (
        cli.main(
            [
                "hold",
                "decoders",
                "-d",
                "3",
                "--hold",
                "6",
                "--shots",
                "100",
                "--bursts",
                "1",
                "--tau",
                "5",
                "--peak-excess",
                "0.1",
                "--decoder",
                "D0",
                "--decoder",
                "F",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert "held / standard" in capsys.readouterr().out
    assert json.loads(out.read_text())["distance"] == 3
