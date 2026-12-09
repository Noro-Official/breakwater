import itertools

import networkx as nx
import numpy as np
import pytest

from breakwater_qec.hal_rise import (
    BurstModel,
    PlacedCode,
    exposure_profile,
    greedy_protection,
    hal_adapter,
    surface_code,
)
from breakwater_qec.hal_rise.exposure import census, erasure_logicals
from breakwater_qec.hal_rise.gf2 import rank


def _has_logical(code, S, check, stab):
    for bits in range(1, 2 ** len(S)):
        v = np.zeros(code.n, np.uint8)
        v[[S[i] for i in range(len(S)) if bits >> i & 1]] = 1
        if not ((check.astype(int) @ v) % 2).any() and rank(np.vstack([stab, v])) > rank(stab):
            return True
    return False


def test_erasure_logicals_match_brute_force_on_every_subset():
    c = surface_code(3)
    for m in range(1, c.n + 1):
        for S in itertools.combinations(range(c.n), m):
            kx, kz = erasure_logicals(c, np.array(S))
            assert (kx > 0) == _has_logical(c, S, c.hz, c.hx)
            assert (kz > 0) == _has_logical(c, S, c.hx, c.hz)


def test_x_and_z_counts_can_differ():
    c = surface_code(3)
    assert erasure_logicals(c, np.array([0, 1, 2])) == (0, 1)


def test_surface_code_parameters_and_pitch():
    for d in (3, 5, 9):
        c = surface_code(d)
        assert (c.n, c.k) == (d * d, 1)
        dd, _, _ = c.positions_mm(1.15)
        assert np.isclose(c.nearest_neighbour_spacing() * 1.15 / c.nearest_neighbour_spacing(), 1.15)
        assert np.isclose(np.sqrt(((dd[0] - dd[1]) ** 2).sum()), 2 * 1.15 / np.sqrt(2))


def test_local_bursts_cannot_erase_a_surface_code_logical():
    """An erasure needs a boundary-to-boundary chain; discs smaller than the patch never contain one."""
    p = exposure_profile(surface_code(9), BurstModel(3 * 1.15))
    assert p.uncorrectable_area_mm2 == 0 and p.max_data_hit >= 9
    big = exposure_profile(surface_code(5), BurstModel(6 * 1.15))
    assert big.uncorrectable_area_mm2 > 0


def test_protection_never_increases_uncorrectable_area():
    c = surface_code(3)
    m = BurstModel(1.6 * 1.15)
    steps = greedy_protection(c, m, 4)
    areas = [exposure_profile(c, m).uncorrectable_area_mm2] + [a for _, a in steps]
    assert all(b <= a + 1e-12 for a, b in zip(areas, areas[1:]))
    assert areas[-1] < areas[0]


def test_census_area_accounts_for_every_impact_point():
    c = surface_code(5)
    m = BurstModel(2.0)
    fps = census(c, m)
    assert sum(f.count for f in fps) * m.step**2 == pytest.approx(exposure_profile(c, m).impact_area_mm2)


def test_json_roundtrip_and_commutation_check():
    c = surface_code(5)
    back = PlacedCode.from_json(c.to_json())
    assert (back.hx == c.hx).all() and (back.hz == c.hz).all() and np.allclose(back.data_xy, c.data_xy)
    with pytest.raises(ValueError):
        PlacedCode("bad", c.hx, c.hx, c.data_xy, c.xcheck_xy, c.xcheck_xy)


class _Node:
    def __init__(self, index, is_data):
        self.index, self.is_data = index, is_data

    def __repr__(self):
        return f"Node({self.index}, {self.is_data})"


class _FakeHAL:
    """Stands in for hal.hal.HardwareAwareLayout: a Tanner graph of qldpc-style nodes and one tier."""

    def __init__(self, code, shuffle_checks=True):
        g = nx.Graph()
        data = [_Node(j, True) for j in range(code.n)]
        rows = [("x", r) for r in code.hx] + [("z", r) for r in code.hz]
        order = list(range(len(rows)))
        if shuffle_checks:
            order = order[::-1]
        checks = [_Node(i, False) for i in range(len(rows))]
        pos = {}
        for j, v in enumerate(data):
            pos[v] = tuple(code.data_xy[j])
        xy = list(code.xcheck_xy) + list(code.zcheck_xy)
        for slot, i in enumerate(order):
            v = checks[slot]
            for q in np.nonzero(rows[i][1])[0]:
                g.add_edge(v, data[q])
            pos[v] = tuple(xy[i])
        nx.set_node_attributes(g, {v: p for v, p in pos.items()}, "pos")
        self.G_tanner = g
        self.tiers = [type("Tier", (), {"G": g})()]
        self.num_tiers = 1

    def benchmark(self):
        raise RuntimeError("not routed")


def test_adapter_recovers_check_types_by_support_not_numbering():
    c = surface_code(5)
    pc = hal_adapter.export(_FakeHAL(c), c.hx, c.hz, "fake")
    assert np.allclose(pc.xcheck_xy, c.xcheck_xy) and np.allclose(pc.zcheck_xy, c.zcheck_xy)
    assert "benchmark_error" in pc.hardware
    assert exposure_profile(pc, BurstModel(2.3)) == exposure_profile(c, BurstModel(2.3)).__class__(
        **{**exposure_profile(c, BurstModel(2.3)).as_dict(), "code": "fake"}
    )


def test_adapter_refuses_a_check_that_matches_no_row():
    c = surface_code(3)
    fake = _FakeHAL(c)
    v = next(v for v in fake.G_tanner.nodes if not v.is_data)
    u = next(u for u in fake.G_tanner.neighbors(v))
    fake.G_tanner.remove_edge(v, u)
    with pytest.raises(ValueError, match="matches no row"):
        hal_adapter.export(fake, c.hx, c.hz, "fake")


def test_adapter_uses_verified_numbering_when_supports_coincide():
    """X check 0 and Z check 0 share a support; only the numbering rule, verified on the others, types them."""
    hx = np.array([[1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1]], np.uint8)
    hz = np.array([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], np.uint8)
    c = PlacedCode(
        "shared", hx, hz, [(0, 0), (2, 0), (4, 0), (0, 2), (2, 2), (4, 2)], [(1, 1), (3, 1)], [(1, 3), (3, 3)]
    )
    pc = hal_adapter.export(_FakeHAL(c, shuffle_checks=False), hx, hz, "fake")
    assert pc.provenance["check_type_rule"] == "numbering, X checks first"
    assert np.allclose(pc.xcheck_xy, c.xcheck_xy) and np.allclose(pc.zcheck_xy, c.zcheck_xy)
    with pytest.raises(ValueError, match="ambiguous"):
        hal_adapter.export(_FakeHAL(c, shuffle_checks=True), hx, hz, "fake")


def test_adapter_refuses_codes_where_numbering_cannot_decide():
    one = np.ones((1, 4), np.uint8)
    c = PlacedCode("422", one, one, [(0, 0), (2, 0), (0, 2), (2, 2)], [(1, 1)], [(1, 3)])
    with pytest.raises(ValueError, match="ambiguous"):
        hal_adapter.export(_FakeHAL(c, shuffle_checks=False), one, one, "fake")


def test_sweep_checks_labels_and_keeps_them(tmp_path):
    from breakwater_qec.hal_rise import sweep

    c = surface_code(3)
    c.provenance = {"code": "[[9, 1, 3]]", "producer": "test"}
    (tmp_path / "a.json").write_text(c.to_json())
    rows = sweep.run(sweep.load_dir(tmp_path), radii=(1.0,))
    assert {r["code"] for r in rows} == {"[[9, 1, 3]]", "surface_d3"}
    c.provenance = {"code": "[[9, 2, 3]]"}
    (tmp_path / "a.json").write_text(c.to_json())
    with pytest.raises(ValueError, match="labelled"):
        sweep.load_dir(tmp_path)


@pytest.mark.parametrize("d,radius,budget", [(3, 1.6, 4), (5, 3.0, 6)])
def test_fast_greedy_matches_the_reference(d, radius, budget):
    from breakwater_qec.hal_rise.protection import greedy_protection_reference

    c, m = surface_code(d), BurstModel(radius * 1.15)
    assert greedy_protection(c, m, budget) == greedy_protection_reference(c, m, budget)


def test_selection_and_pareto():
    from breakwater_qec.hal_rise import selection

    rows = [
        {
            "producer": "EQuS HAL",
            "code": "[[24, 4, 4]]",
            "radius_in_pitches": 4.0,
            "layout": n,
            "hardware_complexity": hc,
            "uncorrectable_area_mm2": u,
        }
        for n, hc, u in [("a", 1.75, 76.0), ("b", 1.76, 46.0), ("c", 1.79, 13.3), ("d", 2.12, 35.4)]
    ]
    s = selection.select(rows, 4.0, tolerance=0.01)[0]
    assert s["eligible"] == 2 and s["chosen"] == "b" and s["cheapest"] == "a"
    assert selection.select(rows, 4.0, tolerance=0.03)[0]["chosen"] == "c"
    assert [x["layout"] for x in selection.pareto(rows, 4.0)["[[24, 4, 4]]"]] == ["a", "b", "c"]


def test_exposure_is_invariant_to_stabilizer_basis_and_grid_aligned_geometry():
    from dataclasses import replace

    import numpy as np

    from breakwater_qec.hal_rise.exposure import BurstModel, exposure_profile
    from breakwater_qec.hal_rise.layout import surface_code

    code = surface_code(3)
    model = BurstModel(radius_mm=1.93, pitch_mm=1.0)
    baseline = exposure_profile(code, model).uncorrectable_area_mm2
    assert baseline > 0
    hx = code.hx.copy()
    hx[0] ^= hx[1]
    rebased = replace(code, hx=hx)
    assert exposure_profile(rebased, model).uncorrectable_area_mm2 == baseline

    # The d=3 square and its quarter-turn lie on the same orientation of the impact grid.
    rotation = np.array([[0, 1], [-1, 0]])
    shift = np.array([4, -6])
    moved = replace(
        code, **{key: getattr(code, key) @ rotation + shift for key in ("data_xy", "xcheck_xy", "zcheck_xy")}
    )
    assert exposure_profile(moved, model).uncorrectable_area_mm2 == baseline


def test_shared_impact_grid_uses_one_domain_per_code():
    from dataclasses import replace

    from breakwater_qec.hal_rise.layout import surface_code
    from breakwater_qec.hal_rise.sweep import run

    original = replace(surface_code(3), provenance={"code": "shared"})
    shift = 4 * original.nearest_neighbour_spacing()
    shifted = replace(
        original,
        name="shifted",
        **{key: getattr(original, key) + shift for key in ("data_xy", "xcheck_xy", "zcheck_xy")},
    )
    rows = run([original, shifted], radii=(1.73,), pitch_mm=1.0, common_grid=True)
    assert rows[0]["impact_area_mm2"] == rows[1]["impact_area_mm2"]
    assert rows[0]["uncorrectable_area_mm2"] == rows[1]["uncorrectable_area_mm2"]
    assert rows[0]["impact_area_mm2"] > run([original], radii=(1.73,), pitch_mm=1.0)[0]["impact_area_mm2"]


def test_fixed_budget_comparison_keeps_original_cost_reference():
    from breakwater_qec.hal_rise.selection import compare

    rows = [
        {
            "producer": "EQuS HAL",
            "code": "test",
            "radius_in_pitches": 4.0,
            "layout": name,
            "refined_from": parent,
            "hardware_complexity": cost,
            "uncorrectable_area_mm2": area,
        }
        for name, parent, cost, area in [
            ("cheap", None, 100, 60),
            ("selected", None, 102, 45),
            ("cheaper_refined", "cheap", 95, 40),
            ("best_refined", "selected", 102, 20),
            ("over_budget", "cheap", 103, 1),
            ("unrouted", "cheap", None, 0),
            ("invalid_cost", "cheap", float("nan"), 0),
        ]
    ]
    (result,) = compare(rows, 4.0)
    assert result["cost_cap"] == 102
    assert result["baseline"]["layout"] == "cheap"
    assert result["selected"]["layout"] == "selected"
    assert result["refined"]["layout"] == "best_refined"
    assert result["refined"]["refined_from"] == "selected"
    assert result["refined_count"] == 3
    assert result["eligible_refined_count"] == 2
    assert compare(rows, 4.0, tolerance=0)[0]["refined"]["layout"] == "cheaper_refined"
    assert compare([rows[0], rows[4]], 4.0)[0]["refined"] is None
    assert compare(rows[2:], 4.0) == []


def test_refine_never_worsens_and_respects_wiring():
    from breakwater_qec.hal_rise.exposure import BurstModel, exposure_profile
    from breakwater_qec.hal_rise.layout import surface_code
    from breakwater_qec.hal_rise.refine import refine, wiring

    c = surface_code(3)
    m = BurstModel(2 * 1.15, 1.15)
    r, log = refine(c, m, iters=60, seed=3)
    assert log["area_after"] <= log["area_before"] + 1e-9
    assert exposure_profile(r, m).uncorrectable_area_mm2 == pytest.approx(log["area_after"])
    assert wiring(r)[0] <= wiring(c)[0] + 1e-9
    assert r.n == c.n and r.k == c.k
    # positions are a permutation of the original sites
    import numpy as np

    key = lambda xy: sorted(map(tuple, np.round(xy, 9)))
    assert key(np.vstack([r.data_xy, r.xcheck_xy, r.zcheck_xy])) == key(
        np.vstack([c.data_xy, c.xcheck_xy, c.zcheck_xy])
    )


def test_incremental_refine_matches_reference():
    import numpy as np

    from breakwater_qec.hal_rise.exposure import BurstModel, exposure_profile
    from breakwater_qec.hal_rise.layout import surface_code
    from breakwater_qec.hal_rise.refine import DataPermutationExposure, _swap, refine, refine_reference

    c = surface_code(5)
    m = BurstModel(2.5 * 1.15, 1.15)
    ev = DataPermutationExposure(c, m)
    assert ev.area == pytest.approx(exposure_profile(c, m).uncorrectable_area_mm2)
    rng = np.random.default_rng(0)
    cur = c
    for _ in range(15):
        a, b = (int(v) for v in rng.choice(c.n, 2, replace=False))
        ar, rows, new = ev.try_swap(a, b)
        ev.commit(a, b, rows, new)
        cur = _swap(cur, "data", a, b)
        assert ar == pytest.approx(exposure_profile(cur, m).uncorrectable_area_mm2)
    r1, l1 = refine(c, m, iters=120, seed=4, max_wire_ratio=1.3)
    r2, l2 = refine_reference(c, m, iters=120, seed=4, max_wire_ratio=1.3)
    assert np.allclose(r1.data_xy, r2.data_xy) and np.allclose(r1.xcheck_xy, r2.xcheck_xy)
    assert l1["area_after"] == pytest.approx(l2["area_after"]) and l1["moves_kept"] == l2["moves_kept"]
