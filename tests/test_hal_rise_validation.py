import numpy as np
import pytest

from breakwater_qec.hal_rise.layout import PlacedCode, surface_code


def _code(**kw):
    base = dict(
        name="t",
        hx=np.array([[1, 1]]),
        hz=np.array([[1, 1]]),
        data_xy=[[0, 0], [1, 0]],
        xcheck_xy=[[0.5, 1]],
        zcheck_xy=[[0.5, -1]],
    )
    base.update(kw)
    return PlacedCode(**base)


def test_valid_code_loads():
    c = _code()
    assert c.n == 2


@pytest.mark.parametrize(
    "kw, msg",
    [
        (dict(hx=np.array([[0, 0]])), "empty support"),
        (dict(data_xy=[[0, 0], [0, 0]]), "more than one qubit"),
        (dict(data_xy=[[0, 0], [np.nan, 0]]), "finite"),
    ],
)
def test_bad_codes_rejected(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _code(**kw)


def test_bad_pitch_and_json_rejected():
    c = surface_code(3)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            c.positions_mm(bad)
    with pytest.raises(ValueError):
        c.positions_mm(1.0, rule="cell", cell_mm=0)
    import json

    j = json.loads(c.to_json())
    j["hx"][0] = [0, j["n"]]
    with pytest.raises(ValueError, match="outside"):
        PlacedCode.from_json(json.dumps(j))
    assert PlacedCode.from_json(c.to_json()).n == c.n


def test_partial_hardening_fades_to_none():
    from breakwater_qec.hal_rise.exposure import BurstModel, exposure_profile

    c = surface_code(5)
    hard = frozenset({"d0", "d12", "d24"})
    area = [
        exposure_profile(c, BurstModel(radius_mm=4.0, protection_factor=f), hard).uncorrectable_area_mm2
        for f in (0.0, 0.5, 0.8, 1.0)
    ]
    assert area == sorted(area)
    assert area[-1] == exposure_profile(c, BurstModel(radius_mm=4.0)).uncorrectable_area_mm2
    assert BurstModel(radius_mm=4.0, protection_factor=0.1).protected_radius_mm == 0.0
    with pytest.raises(ValueError):
        BurstModel(radius_mm=4.0, protection_factor=1.5)


def test_optimize_records_partial_hardening():
    import breakwater_qec as bw

    r = bw.optimize(bw.Device.surface_code(3), radius_mm=3.0, budget=1, protection_factor=0.6)
    d = r.device()
    assert d.layout.hardware["protection_factor"] == 0.6
    full = bw.exposure(d, radius_mm=3.0, protection_factor=0.0).rows[0]["uncorrectable_area_mm2"]
    part = bw.exposure(d, radius_mm=3.0).rows[0]["uncorrectable_area_mm2"]
    none = bw.exposure(bw.Device.surface_code(3), radius_mm=3.0).rows[0]["uncorrectable_area_mm2"]
    assert full <= part <= none
