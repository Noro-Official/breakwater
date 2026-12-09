"""Export EQuS HAL layouts as `PlacedCode` files.

This is the only module that imports HAL (https://github.com/EQuS/HAL, MIT licence). It runs where HAL and
its dependencies are installed (the `hal-rise` CI workflow pins the HAL commit) and writes plain JSON, so
the rest of Breakwater never loads HAL objects or its pickled artifacts.

Check types are never assumed. A numbering rule (X checks first, or Z checks first) is accepted only if
every check node's data-qubit neighbours equal the support of the row the rule assigns it; this also
resolves codes where an X and a Z check share a support. If no rule verifies, each check is matched to the
unique row with its support, and an ambiguous or unmatched check raises, so a change in qldpc's
conventions fails loudly instead of silently swapping X and Z.
"""

from __future__ import annotations

import numpy as np

from .layout import PlacedCode

HAL_REPOSITORY = "https://github.com/EQuS/HAL"


def code_matrices(code) -> tuple[np.ndarray, np.ndarray]:
    """(Hx, Hz) of a qldpc/HAL CSS code object as plain uint8 arrays."""
    for ax, az in (("matrix_x", "matrix_z"), ("hx", "hz"), ("Hx", "Hz"), ("HX", "HZ")):
        if hasattr(code, ax) and hasattr(code, az):
            hx, hz = getattr(code, ax), getattr(code, az)
            return (
                np.asarray(hx.view(np.ndarray) if hasattr(hx, "view") else hx).astype(np.uint8) % 2,
                np.asarray(hz.view(np.ndarray) if hasattr(hz, "view") else hz).astype(np.uint8) % 2,
            )
    raise AttributeError("code exposes no X/Z parity-check matrices")


def _node_is_data(node) -> bool:
    if hasattr(node, "is_data"):
        return bool(node.is_data)
    raise TypeError(f"Tanner-graph node {node!r} has no is_data attribute")


def _node_index(node) -> int:
    return int(node.index)


def export(
    hal,
    hx: np.ndarray,
    hz: np.ndarray,
    name: str,
    provenance: dict | None = None,
    check_map: dict | None = None,
) -> PlacedCode:
    """PlacedCode from a placed and routed `hal.hal.HardwareAwareLayout`.

    `check_map`, if given, maps a check node's index to ("x" | "z", row), for code families whose Tanner
    graph HAL builds with its own numbering (generalized toric codes); it is verified like any other rule.
    """
    if not hal.tiers:
        raise ValueError("HAL layout has not been placed")
    graph = hal.tiers[0].G
    tanner = hal.G_tanner
    pos = {v: graph.nodes[v]["pos"] for v in graph.nodes if "pos" in graph.nodes[v]}
    missing = [v for v in tanner.nodes if v not in pos]
    if missing:
        raise ValueError(f"{len(missing)} Tanner nodes have no tier-0 position")
    n = hx.shape[1]
    data = {_node_index(v): v for v in tanner.nodes if _node_is_data(v)}
    if sorted(data) != list(range(n)):
        raise ValueError("data-node indices are not 0..n-1")
    # an edge whose stored coefficient is zero (HAL keeps edges whose terms cancel) is not in the support
    supports = {
        v: tuple(
            sorted(
                _node_index(u)
                for u in tanner.neighbors(v)
                if _node_is_data(u) and int(tanner.edges[v, u].get("val", 1)) != 0
            )
        )
        for v in tanner.nodes
        if not _node_is_data(v)
    }
    xsup = [tuple(np.nonzero(r)[0]) for r in hx]
    zsup = [tuple(np.nonzero(r)[0]) for r in hz]
    assign, rule = None, None
    if check_map is not None:
        a = {v: check_map[_node_index(v)] for v in supports if _node_index(v) in check_map}
        if len(a) != len(supports) or not _verified(a, supports, xsup, zsup):
            raise ValueError("the supplied check map does not reproduce every check's support")
        assign, rule = a, "code family numbering (verified)"
    if assign is None:
        assign, rule = _assign_by_numbering(supports, xsup, zsup)
    if assign is None:
        assign, rule = _assign_by_support(supports, xsup, zsup), "support matching"
    xpos = [None] * len(hx)
    zpos = [None] * len(hz)
    for v, (kind, i) in assign.items():
        (xpos if kind == "x" else zpos)[i] = pos[v]
    if any(p is None for p in xpos + zpos):
        raise ValueError("some rows of Hx or Hz have no check node")
    try:
        bench = hal.benchmark().iloc[0].to_dict()
        hardware: dict[str, float | str] = {k: float(v) for k, v in bench.items()}
    except Exception as exc:  # routing can fail on hard instances; keep the placement, say why
        hardware = {"benchmark_error": repr(exc)}
    hardware["num_tiers"] = float(hal.num_tiers)
    prov = {
        "producer": "EQuS HAL",
        "repository": HAL_REPOSITORY,
        "check_type_rule": rule,
        **(provenance or {}),
    }
    return PlacedCode(
        name,
        hx,
        hz,
        np.array([pos[data[j]] for j in range(n)], float),
        np.array(xpos, float),
        np.array(zpos, float),
        hardware,
        prov,
    )


def _verified(a, supports, xsup, zsup) -> bool:
    rows = sorted(a.values())
    return len(set(rows)) == len(rows) == len(xsup) + len(zsup) and all(
        supports[v] == (xsup if k == "x" else zsup)[i] for v, (k, i) in a.items()
    )


def generalized_toric_check_map(code) -> dict:
    """Check-node numbering of HAL's GeneralizedToricCode graph, computed with HAL's own index functions
    (`_build_custom_matrices`): X check s is node 2*(s // beta)*beta + s % beta, Z check s is
    `_get_qubit_index(row, col, -1, 0, 1, ...)`."""
    alpha = code.lattice_vectors[0][1]
    beta, gamma = code.lattice_vectors[1]
    out = {}
    for s in range(alpha * beta):
        row, col = divmod(s, beta)
        xi = int(2 * row * beta + col)
        zi = int(code._get_qubit_index(row, col, -1, 0, 1, alpha, beta, gamma))
        if xi in out or zi in out or xi == zi:
            raise ValueError("generalized toric check numbering collides")
        out[xi] = ("x", s)
        out[zi] = ("z", s)
    return out


def _assign_by_numbering(supports, xsup, zsup):
    mx, mz = len(xsup), len(zsup)
    idx = sorted(_node_index(v) for v in supports)
    if idx != list(range(mx + mz)):
        return None, None
    rules = {
        "numbering, X checks first": lambda i: ("x", i) if i < mx else ("z", i - mx),
        "numbering, Z checks first": lambda i: ("z", i) if i < mz else ("x", i - mz),
    }
    ok = {}
    for name, f in rules.items():
        a = {v: f(_node_index(v)) for v in supports}
        if _verified(a, supports, xsup, zsup):
            ok[name] = a
    if len(ok) == 2 and list(ok.values())[0] != list(ok.values())[1]:
        raise ValueError("both numbering rules reproduce every support but disagree: types are ambiguous")
    if ok:
        name = next(iter(ok))
        return ok[name], name
    return None, None


def _assign_by_support(supports, xsup, zsup):
    xrows = {s: i for i, s in enumerate(xsup)}
    zrows = {s: i for i, s in enumerate(zsup)}
    if len(xrows) != len(xsup) or len(zrows) != len(zsup):
        raise ValueError("repeated check rows and no verified numbering rule: types are ambiguous")
    out = {}
    for v, sup in supports.items():
        inx, inz = sup in xrows, sup in zrows
        if inx and inz:
            raise ValueError(f"check support {sup} is both an X and a Z row; type is ambiguous")
        if not (inx or inz):
            raise ValueError(f"check node {v!r} matches no row of Hx or Hz")
        out[v] = ("x", xrows[sup]) if inx else ("z", zrows[sup])
    return out
