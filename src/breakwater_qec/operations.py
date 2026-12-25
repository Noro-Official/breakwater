"""Annotated lattice-surgery operations and their static exposure maps.

An operation is described the way PACER's simulator describes the lattice-surgery CNOT
(`pacer_cnot_surgery.cnot_layout`): a set of sites with coordinates and roles, a set of named stabilizer
tables (each mapping an ancilla to its check type and data support), the sequence of tables active round by
round, and the merges, each with the check type whose product it measures. Everything the static exposure
map needs follows from that annotation; no simulation is involved.

The static exposure map reports, for every protectable ancilla and every merge:

* whether the ancilla measures the merge's measured type (PACER finding: protection should follow the check
  type measured during each merge);
* its typed depth: steps from the checks that exist only during the merge, through checks of the measured
  type that share a data qubit (`p1core.typed_depth`);
* how many rounds it is measured during the merge, and how many temporal boundaries (merge start or end) its
  check crosses, where report errors are most damaging (PACER finding: temporal boundaries drive risk);
* which data qubits it touches, so ancilla-to-data propagation paths are explicit.

The typed band of width w is then every measured-type ancilla with typed depth <= w, as in Eq. (main-band).

Geometry helpers reproduce `pacer_lattice_surgery.plaquette_type` and `pacer_cnot_surgery.rect_plaquettes`.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, field


def plaquette_type(x: int, y: int) -> str:
    return "X" if ((x + y) // 2) % 2 == 1 else "Z"


def rect_plaquettes(x0: int, x1: int, y0: int, y1: int) -> dict:
    """{(cx, cy): (type, support)} for the rectangle of data qubits with odd coordinates in [x0, x1] x [y0, y1]."""
    out: dict[tuple[int, int], tuple[str, tuple[tuple[int, int], ...]]] = {}
    for cx in range(x0 - 1, x1 + 2, 2):
        for cy in range(y0 - 1, y1 + 2, 2):
            sup = tuple(
                (cx + dx, cy + dy)
                for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
                if x0 <= cx + dx <= x1 and y0 <= cy + dy <= y1
            )
            t = plaquette_type(cx, cy)
            if len(sup) == 4:
                out[(cx, cy)] = (t, sup)
            elif len(sup) == 2:
                horizontal_edge = cy in (y0 - 1, y1 + 1)
                if (horizontal_edge and t == "X") or (not horizontal_edge and t == "Z"):
                    out[(cx, cy)] = (t, sup)
    return out


@dataclass
class Merge:
    name: str
    table: str
    measured_type: str  # "Z" for a Z-parity merge, "X" for an X-parity merge
    rounds: tuple[int, int]  # [start, stop)
    in_frame: bool = True  # False for a merge whose outcome a later merge of the same parity replaces


@dataclass
class Operation:
    """An annotated stabilizer-level lattice-surgery operation."""

    name: str
    distance: int
    coordinates: dict[int, tuple[int, int]]
    role: dict[int, str]  # data | X-anc | Z-anc
    region: dict[int, str]
    merge_only: frozenset
    tables: dict[str, dict[int, tuple[str, tuple[int, ...]]]]
    rounds: list[str]
    merges: list[Merge]
    approximations: list[str] = field(default_factory=list)

    @property
    def sites(self) -> list[int]:
        return sorted(self.coordinates)

    @property
    def protectable(self) -> list[int]:
        """Ancillas that exist outside the merges: the only places static protection can be fabricated."""
        return [q for q in self.sites if self.role[q] != "data" and q not in self.merge_only]

    def validate(self) -> None:
        for name, table in self.tables.items():
            for a, (t, sup) in table.items():
                if self.role[a] != f"{t}-anc":
                    raise ValueError(f"table {name}: ancilla {a} has role {self.role[a]} but check type {t}")
                if any(self.role[q] != "data" for q in sup):
                    raise ValueError(f"table {name}: check {a} touches a non-data site")
        for t in self.rounds:
            if t not in self.tables:
                raise ValueError(f"round uses unknown table {t}")
        for m in self.merges:
            if any(self.rounds[r] != m.table for r in range(*m.rounds)):
                raise ValueError(f"merge {m.name}: rounds {m.rounds} do not all use table {m.table}")

    def to_json(self) -> str:
        return json.dumps(
            {
                "name": self.name,
                "distance": self.distance,
                "approximations": self.approximations,
                "sites": [
                    {
                        "id": q,
                        "xy": list(self.coordinates[q]),
                        "role": self.role[q],
                        "region": self.region[q],
                        "merge_only": q in self.merge_only,
                    }
                    for q in self.sites
                ],
                "tables": {
                    n: {str(a): {"type": t, "support": list(s)} for a, (t, s) in tab.items()}
                    for n, tab in self.tables.items()
                },
                "rounds": self.rounds,
                "merges": [asdict(m) for m in self.merges],
            },
            indent=1,
        )

    @classmethod
    def from_json(cls, text: str) -> Operation:
        j = json.loads(text)
        sites = j["sites"]
        op = cls(
            j["name"],
            j["distance"],
            {s["id"]: tuple(s["xy"]) for s in sites},
            {s["id"]: s["role"] for s in sites},
            {s["id"]: s["region"] for s in sites},
            frozenset(s["id"] for s in sites if s["merge_only"]),
            {
                n: {int(a): (c["type"], tuple(c["support"])) for a, c in tab.items()}
                for n, tab in j["tables"].items()
            },
            list(j["rounds"]),
            [
                Merge(m["name"], m["table"], m["measured_type"], tuple(m["rounds"]), m.get("in_frame", True))
                for m in j["merges"]
            ],
            list(j.get("approximations", [])),
        )
        op.validate()
        return op


def _assemble(name, d, groups, tables_xy, rounds, merges, approximations=()) -> Operation:
    """Builds an Operation from data coordinates by region and stabilizer tables keyed by plaquette centre."""
    data_xy = [c for _, pts in groups for c in pts]
    anc_xy = sorted({c for t in tables_xy.values() for c in t}, key=lambda c: (c[1], c[0]))
    typ: dict[tuple[int, int], str] = {}
    for t in tables_xy.values():
        for c, (ty, _s) in t.items():
            if typ.setdefault(c, ty) != ty:
                raise AssertionError("a plaquette centre changes type between phases")
    id_of = {c: i for i, c in enumerate(data_xy + anc_xy)}
    region, role = {}, {}
    for reg, pts in groups:
        for c in pts:
            region[id_of[c]], role[id_of[c]] = reg, "data"
    first = next(iter(tables_xy))
    for c in anc_xy:
        role[id_of[c]] = f"{typ[c]}-anc"
        region[id_of[c]] = _anc_region(c, groups) if c in tables_xy[first] else "seam"
    seam_regions = {reg for reg, _ in groups if reg.startswith("seam")}
    merge_only = frozenset(
        id_of[c] for c in data_xy + anc_xy if region[id_of[c]] in seam_regions or region[id_of[c]] == "seam"
    )
    tables = {
        n: {id_of[c]: (ty, tuple(id_of[s] for s in sup)) for c, (ty, sup) in t.items()}
        for n, t in tables_xy.items()
    }
    op = Operation(
        name,
        d,
        {i: c for c, i in id_of.items()},
        role,
        region,
        merge_only,
        tables,
        rounds,
        merges,
        list(approximations),
    )
    op.validate()
    return op


def _anc_region(c, groups) -> str:
    """Region of a patch ancilla: the patch whose data it neighbours."""
    for reg, pts in groups:
        if reg.startswith("seam"):
            continue
        if any(abs(c[0] - x) == 1 and abs(c[1] - y) == 1 for x, y in pts):
            return reg
    return "?"


PACER_SCHEDULE = {
    "pre": 12,
    "post": 12,
}  # data/count_sweep/config.json; gap defaults to t_merge, t_merge to d


def cnot(
    d: int,
    pre: int = PACER_SCHEDULE["pre"],
    t_merge: int | None = None,
    gap: int | None = None,
    post: int = PACER_SCHEDULE["post"],
    hold: int = 0,
    merge_again: int = 0,
) -> Operation:
    """PACER's lattice-surgery CNOT (control C, helper A, target T): ZZ merge of A and C, then XX merge of A and T.

    Defaults follow PACER's p1 schedule: 12 separate rounds, t_merge = d, a gap of t_merge, then 12 post rounds.
    hold: extra rounds the ZZ merge stays open before the split (hold the merge, `breakwater_qec.hold`).
    merge_again: rounds of a second ZZ merge, after `gap` separate rounds and right before the XX merge. It
    measures the same parity again, which works at any time before XX starts (PACER V48, Theorem 4), and its
    outcome replaces the first one in the logical frame. The gate is delayed by gap + merge_again rounds.
    """
    f = lambda v: d if v is None else int(v)  # noqa: E731
    gap = f(t_merge) if gap is None else int(gap)
    S, hi = 2 * d + 2, 2 * d - 1
    odd = range(1, hi + 1, 2)
    A = [(x, y) for y in odd for x in odd]
    C = [(x, y + S) for x, y in A]
    T = [(x + S, y) for x, y in A]
    seam_row = [(x, hi + 2) for x in odd]
    seam_col = [(hi + 2, y) for y in odd]
    rA, rC, rT = (1, hi, 1, hi), (1, hi, 1 + S, hi + S), (1 + S, hi + S, 1, hi)
    tabs = {
        "sep": {**rect_plaquettes(*rA), **rect_plaquettes(*rC), **rect_plaquettes(*rT)},
        "zz": {**rect_plaquettes(1, hi, 1, hi + S), **rect_plaquettes(*rT)},
        "xx": {**rect_plaquettes(1, hi + S, 1, hi), **rect_plaquettes(*rC)},
        "post": {**rect_plaquettes(*rC), **rect_plaquettes(*rT)},
    }
    pre_, tm, post_ = f(pre), f(t_merge), f(post)
    if hold < 0:
        raise ValueError("hold must be >= 0")
    again = int(merge_again)
    if again < 0 or (again and gap < 1):
        raise ValueError("merge_again must be >= 0 and needs at least one separate round (gap) before it")
    tz = tm + int(hold)
    rounds = ["sep"] * pre_ + ["zz"] * tz + ["sep"] * gap + ["zz"] * again + ["xx"] * tm + ["post"] * post_
    xx = pre_ + tz + gap + again
    merges = [Merge("zz", "zz", "Z", (pre_, pre_ + tz), in_frame=not again)]
    if again:
        merges.append(Merge("zz_again", "zz", "Z", (xx - again, xx)))
    merges.append(Merge("xx", "xx", "X", (xx, xx + tm)))
    groups = [("A", A), ("C", C), ("T", T), ("seam_zz", seam_row), ("seam_xx", seam_col)]
    name = f"cnot_d{d}" + (f"_hold{hold}" if hold else "") + (f"_again{again}" if again else "")
    return _assemble(name, d, groups, tabs, rounds, merges)


def parity_measurement(
    d: int,
    patches: int = 3,
    pre: int = PACER_SCHEDULE["pre"],
    t_merge: int | None = None,
    post: int = PACER_SCHEDULE["post"],
) -> Operation:
    """Multi-patch Z-parity measurement: `patches` patches stacked vertically, merged across `patches - 1` seams.

    Built independently of the CNOT with the same geometry conventions. With two patches its merge is the
    CNOT's ZZ merge of A and C. No non-Clifford step is involved, so no approximation is declared.
    """
    if patches < 2:
        raise ValueError("at least two patches")
    f = lambda v: d if v is None else int(v)  # noqa: E731
    S, hi = 2 * d + 2, 2 * d - 1
    odd = range(1, hi + 1, 2)
    P = [[(x, y + k * S) for y in odd for x in odd] for k in range(patches)]
    seams = [[(x, hi + 2 + k * S) for x in odd] for k in range(patches - 1)]
    sep = {}
    for k in range(patches):
        sep.update(rect_plaquettes(1, hi, 1 + k * S, hi + k * S))
    tabs = {"sep": sep, "merged": rect_plaquettes(1, hi, 1, hi + (patches - 1) * S), "post": dict(sep)}
    pre_, tm, post_ = f(pre), f(t_merge), f(post)
    rounds = ["sep"] * pre_ + ["merged"] * tm + ["post"] * post_
    groups = [(f"P{k}", P[k]) for k in range(patches)] + [(f"seam_{k}", seams[k]) for k in range(patches - 1)]
    return _assemble(
        f"z_parity_{patches}patch_d{d}",
        d,
        groups,
        tabs,
        rounds,
        [Merge("merged", "merged", "Z", (pre_, pre_ + tm))],
    )


# --------------------------------------------------------------------------------------- exposure map
def typed_depth(op: Operation) -> dict[str, dict[int, int]]:
    """Per merge: steps from merge-only checks through measured-type checks sharing a data qubit.

    Protectable measured-type ancillas not reached get 99 (not in that merge), as in `p1core.typed_depth`.
    """
    base = op.tables[op.rounds[0]]
    out = {}
    for m in op.merges:
        chk = {a: set(s) for a, (t, s) in op.tables[m.table].items() if t == m.measured_type}
        byq: dict = {}
        for a, s in chk.items():
            for q in s:
                byq.setdefault(q, []).append(a)
        dist = {a: 0 for a in chk if a not in base}
        dq = deque(dist)
        while dq:
            a = dq.popleft()
            for q in chk[a]:
                for b in byq[q]:
                    if b not in dist:
                        dist[b] = dist[a] + 1
                        dq.append(b)
        out[m.name] = {q: dist.get(q, 99) for q in op.protectable if op.role[q] == f"{m.measured_type}-anc"}
    return out


@dataclass
class SiteExposure:
    site: int
    xy: tuple[int, int]
    role: str
    region: str
    merge: str
    measured_type: bool
    typed_depth: int | None
    rounds_measured: int
    boundaries_crossed: int
    support_changes: int
    data_touched: int


def exposure(op: Operation) -> list[SiteExposure]:
    """Static exposure of every protectable ancilla in every merge (see module docstring)."""
    depth = typed_depth(op)
    out = []
    for m in op.merges:
        start, stop = m.rounds
        before = op.tables[op.rounds[start - 1]] if start > 0 else {}
        after = op.tables[op.rounds[stop]] if stop < len(op.rounds) else {}
        during = op.tables[m.table]
        for q in op.protectable:
            in_merge = q in during
            measured = op.role[q] == f"{m.measured_type}-anc"
            crossings = int(in_merge and q in before) + int(in_merge and q in after)
            changes = 0
            for other in (before, after):
                if in_merge and q in other and set(other[q][1]) != set(during[q][1]):
                    changes += 1
            out.append(
                SiteExposure(
                    q,
                    op.coordinates[q],
                    op.role[q],
                    op.region[q],
                    m.name,
                    measured,
                    depth[m.name].get(q) if measured else None,
                    (stop - start) if in_merge else 0,
                    crossings,
                    changes,
                    len(during[q][1]) if in_merge else 0,
                )
            )
    return out


def canonical_tables(op: Operation) -> str:
    """sha256 of the stabilizer tables written in coordinates, independent of site numbering."""
    import hashlib

    rows = sorted(
        (n, op.coordinates[a], t, tuple(sorted(op.coordinates[q] for q in s)))
        for n, tab in op.tables.items()
        for a, (t, s) in tab.items()
    )
    return hashlib.sha256(repr(rows).encode()).hexdigest()


def typed_band(op: Operation, w: int | tuple[int, ...]) -> set[int]:
    """Measured-type protectable ancillas with typed depth <= w in some merge (w per merge, or one for all)."""
    depth = typed_depth(op)
    ws = [w] * len(op.merges) if isinstance(w, int) else list(w)
    return {q for m, wm in zip(op.merges, ws) for q, dd in depth[m.name].items() if dd <= wm}


def exposure_summary(op: Operation, w: int = 5) -> dict:
    """Counts that describe where the typed rule would put protection, per merge and overall."""
    ex = exposure(op)
    band = typed_band(op, w)
    per_merge = {}
    for m in op.merges:
        rows = [e for e in ex if e.merge == m.name and e.measured_type]
        per_merge[m.name] = {
            "measured_type": m.measured_type,
            "rounds": list(m.rounds),
            "measured_type_ancillas": len(rows),
            "in_band": sum(1 for e in rows if e.typed_depth is not None and e.typed_depth <= w),
            "support_changes_at_boundaries": sum(1 for e in rows if e.support_changes > 0),
            "opposite_type_support_changes": sum(
                1 for e in ex if e.merge == m.name and not e.measured_type and e.support_changes > 0
            ),
            "max_typed_depth_reached": max(
                (e.typed_depth for e in rows if e.typed_depth not in (None, 99)), default=None
            ),
        }
    return {
        "operation": op.name,
        "distance": op.distance,
        "w": w,
        "protectable_ancillas": len(op.protectable),
        "typed_band_size": len(band),
        "per_merge": per_merge,
    }


def exposure_ascii(op: Operation, w: int = 5) -> str:
    """A text map of the operation: data '.', protectable ancilla in the typed band 'B', other ancilla 'o',
    merge-only sites 's'. Rows run top to bottom in decreasing y."""
    band = typed_band(op, w)
    xs = [c[0] for c in op.coordinates.values()]
    ys = [c[1] for c in op.coordinates.values()]
    grid = {}
    for q, (x, y) in op.coordinates.items():
        if q in op.merge_only:
            ch = "s"
        elif op.role[q] == "data":
            ch = "."
        else:
            ch = "B" if q in band else "o"
        grid[(x, y)] = ch
    lines = []
    for y in range(max(ys), min(ys) - 1, -1):
        lines.append("".join(grid.get((x, y), " ") for x in range(min(xs), max(xs) + 1)).rstrip())
    return "\n".join(line for line in lines if line.strip())


# --------------------------------------------------------------------------------------- report
def builtin(name: str, d: int) -> Operation:
    if name == "cnot":
        return cnot(d)
    if name.startswith("parity"):
        return parity_measurement(d, int(name[len("parity") :] or 3))
    raise KeyError(f"unknown operation {name!r}: cnot, parity2, parity3, ...")


def report_markdown(names=("cnot", "parity2", "parity3", "parity4"), distances=(9, 13), w: int = 5) -> str:
    out = [
        "# Static exposure maps",
        "",
        "Generated by `breakwater exposure`. No simulation: everything below follows from the annotated stabilizer",
        "tables, the round schedule and the merges (PACER's p1 schedule: 12 separate rounds, t_merge = d, a gap of",
        "t_merge between merges, 12 closing rounds). The CNOT annotation is checked in the test suite against",
        "PACER's own `cnot_layout` at simulator commit e50dc7a: same tables, roles, merge-only sites and typed",
        "depths at d = 3, 5, 9 and 13.",
        "",
        f"The typed band is every measured-type ancilla within typed depth {w} of a merge-only check (Eq. main-band).",
        "",
        "| operation | d | merges | protectable ancillas | typed band | share | band by region | opposite-type checks that change support |",
        "|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for d in distances:
        for n in names:
            op = builtin(n, d)
            s = exposure_summary(op, w)
            band = typed_band(op, w)
            reg: dict = {}
            for q in band:
                reg[op.region[q]] = reg.get(op.region[q], 0) + 1
            merges = ", ".join(f"{k} ({v['measured_type']})" for k, v in s["per_merge"].items())
            opp = sum(v["opposite_type_support_changes"] for v in s["per_merge"].values())
            out.append(
                f"| {op.name} | {d} | {merges} | {s['protectable_ancillas']} | {s['typed_band_size']} | "
                f"{s['typed_band_size'] / s['protectable_ancillas']:.0%} | "
                + ", ".join(f"{k} {v}" for k, v in sorted(reg.items()))
                + f" | {opp} |"
            )
    out += [
        "",
        "## What the maps say",
        "",
        "No measured-type check changes its support at a merge boundary in any of these operations. The measured",
        "product is assembled from the merge-only seam checks, while the checks that change weight at the boundary",
        "are all of the opposite type. Boundary exposure of the measured type therefore enters only through the",
        "seam, which is consistent with anchoring the band there.",
        "",
        "A single Z-parity measurement puts its whole band on Z checks. The CNOT splits the same kind of band",
        "between a Z merge and an X merge. A type-blind layout of equal size spends about half its protection on",
        "X checks, which are outside the measured type of a Z-parity merge; in the CNOT some of those X checks",
        "belong to the band of the other merge. This is a static prediction, not a result. It says the typed",
        "advantage over the shallow layout should be at least as large for multi-patch parity as for the CNOT,",
        "and simulation can test it.",
        "",
        "With three or more patches the interior patches are reached from two seams. At d = 9 the middle patch",
        "of a three-patch parity has all 40 of its Z checks inside the w = 5 band, against 25 for an end patch;",
        "at d = 13 it is 70 of 84. Interior patches are exposed from both sides, so the band width chosen on the",
        "CNOT's two-patch merges may not transfer, and should be rechecked by simulation before it is used there.",
        "",
        "## d = 5 three-patch parity, w = 2",
        "",
        "`B` measured-type ancilla in the band, `o` other protectable ancilla, `.` data, `s` merge-only site.",
        "",
        "```",
        exposure_ascii(parity_measurement(5, 3), 2),
        "```",
        "",
    ]
    return "\n".join(out)
