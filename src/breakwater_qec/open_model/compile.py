"""Compile an annotated lattice-surgery operation (`operations.Operation`) into a Stim circuit.

This is Breakwater's own, PACER-independent circuit builder. Every round measures the checks of that
round's stabilizer table with one ancilla per check, four CNOT layers in the standard hook-safe order, and
reset-and-measure ancillas. Data qubits enter the circuit when they first appear in a table (prepared in
the basis of the merge that introduces them, or of the experiment for the initial patches) and are measured
when they leave (in the basis of the merge they belonged to, or of the experiment at the end).

Detectors and observables are not derived by hand. Every candidate (each check compared with its previous
measurement or with the preparation of its qubits, and every product of final logical operators and merge
outcomes) is tested in the noiseless circuit, and only deterministic ones are kept. Wrong guesses about
lattice-surgery bookkeeping therefore cost detectors, never correctness, and `CompiledOperation.report`
says what was kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..operations import Operation

# Hook-safe order for this geometry (Z logicals are rows, X logicals columns): an ancilla fault after two
# CNOTs spreads to the last two data qubits, which must lie across the matching logical. X checks finish on a
# horizontal pair (X logicals are vertical) and Z checks on a vertical pair (Z logicals are horizontal).
OFFSETS = {"X": [(1, 1), (-1, 1), (1, -1), (-1, -1)], "Z": [(1, 1), (1, -1), (-1, 1), (-1, -1)]}


@dataclass
class CompiledOperation:
    circuit: object  # stim.Circuit, noiseless, with detectors and observables
    basis: str
    qubit_index: dict[int, int]  # operation site id -> stim qubit
    coords: dict[int, tuple[int, int]]  # stim qubit -> (x, y)
    ancilla_records: list[dict]  # one per (round, ancilla): {"round", "site", "rec"} (absolute index)
    data_records: list[dict]  # one per data measurement: {"round", "site", "rec", "basis"}
    rounds: int
    observables: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)


def _support_xy(op: Operation, table: str, anc: int) -> list[tuple[int, int]]:
    return [op.coordinates[q] for q in op.tables[table][anc][1]]


OPPOSITE = {"X": "Z", "Z": "X"}


def compile_operation(
    op: Operation,
    basis: str = "Z",
    check_shots: int = 96,
    prep: dict | None = None,
    measure: dict | None = None,
    link_merges: bool = True,
) -> CompiledOperation:
    """`prep` / `measure` override the basis per region for patch data (e.g. a helper patch prepared in X
    and measured in Z, as in a lattice-surgery CNOT). Seam data of a merge measuring P are prepared and
    measured in the opposite basis, so the merge measures the P-type logical product and the split
    restores the patches.

    link_merges: when an operation measures the same parity in two merges, add one detector that compares the
    last reports of the first with the first reports of the second, so a decoder uses both. False leaves the
    merges unconnected: only the later outcome counts, as in the matcher of PACER V48."""
    prep, measure = dict(prep or {}), dict(measure or {})
    import stim  # noqa: PLC0415  (optional dependency: breakwater-qec[open])

    if basis not in ("X", "Z"):
        raise ValueError("basis must be X or Z")
    merge_of_round = {r: m for m in op.merges for r in range(*m.rounds)}
    sites = op.sites
    qi = {s: i for i, s in enumerate(sites)}
    xy_site = {op.coordinates[s]: s for s in sites}
    c = stim.Circuit()
    for s in sites:
        x, y = op.coordinates[s]
        c.append("QUBIT_COORDS", [qi[s]], [x, y])

    n_meas = 0
    anc_recs: list[dict] = []
    data_recs: list[dict] = []
    live: set[int] = set()
    prep_basis: dict[int, str] = {}

    def data_in(table: str) -> set[int]:
        return {q for (_t, sup) in op.tables[table].values() for q in sup}

    R = len(op.rounds)
    entered: dict[int, int] = {}  # data qubit -> round it was prepared
    for r, table in enumerate(op.rounds):
        need = data_in(table)
        new = sorted(need - live)
        if new:
            for b in ("Z", "X"):
                grp = [q for q in new if _data_basis(op, q, merge_of_round.get(r), basis, prep) == b]
                for q in grp:
                    prep_basis[q] = b
                if grp:
                    c.append("R" if b == "Z" else "RX", [qi[q] for q in grp])
            live |= set(new)
            for q in new:
                entered[q] = r
        gone = sorted(live - need)
        if gone:
            for b in ("Z", "X"):
                grp = [q for q in gone if _data_basis(op, q, merge_of_round.get(r - 1), basis, measure) == b]
                if not grp:
                    continue
                c.append("M" if b == "Z" else "MX", [qi[q] for q in grp])
                for q in grp:
                    data_recs.append({"round": r, "site": q, "rec": n_meas, "basis": b})
                    n_meas += 1
            live -= set(gone)
        c.append("TICK")
        checks = op.tables[table]
        xs = sorted(a for a, (t, _s) in checks.items() if t == "X")
        zs = sorted(a for a, (t, _s) in checks.items() if t == "Z")
        c.append("R", [qi[a] for a in xs + zs])
        c.append("H", [qi[a] for a in xs])
        c.append("TICK")
        for k in range(4):
            pairs: list[int] = []
            for a in xs + zs:
                t, sup = checks[a]
                ax, ay = op.coordinates[a]
                dx, dy = OFFSETS[t][k]
                tgt = xy_site.get((ax + dx, ay + dy))
                if tgt is None or tgt not in sup:
                    continue
                pairs += [qi[a], qi[tgt]] if t == "X" else [qi[tgt], qi[a]]
            if pairs:
                c.append("CX", pairs)
            c.append("TICK")
        c.append("H", [qi[a] for a in xs])
        c.append("M", [qi[a] for a in xs + zs])
        for a in xs + zs:
            anc_recs.append({"round": r, "site": a, "rec": n_meas})
            n_meas += 1
        c.append("TICK")
    final = sorted(live)
    for b in ("Z", "X"):
        grp = [q for q in final if measure.get(op.region[q], basis) == b]
        if not grp:
            continue
        c.append("M" if b == "Z" else "MX", [qi[q] for q in grp])
        for q in grp:
            data_recs.append({"round": R, "site": q, "rec": n_meas, "basis": b})
            n_meas += 1

    # ---------------------------------------------------------------- candidate detectors
    by_anc: dict[int, list[dict]] = {}
    for rec_ in anc_recs:
        by_anc.setdefault(rec_["site"], []).append(rec_)
    data_meas = {(d["site"], d["round"]): d for d in data_recs}
    cands: list[tuple[list[int], tuple[float, float, float]]] = []
    for a, arecs in by_anc.items():
        x, y = op.coordinates[a]
        for i, cur in enumerate(arecs):
            t, sup = op.tables[op.rounds[cur["round"]]][a]
            if (
                i
                and arecs[i - 1]["round"] == cur["round"] - 1
                and set(op.tables[op.rounds[cur["round"] - 1]][a][1]) == set(sup)
            ):
                cands.append(([arecs[i - 1]["rec"], cur["rec"]], (x, y, cur["round"])))
            else:
                # A check compared with nothing but its qubits' preparation is a candidate only when every
                # qubit was prepared this round. Otherwise the detector can reach back to an old preparation
                # (a seam check that is new at a merge, whose patch half is fixed only because the patch
                # began in |+>): single faults between then and now fire three detectors, which a matching
                # decoder cannot decompose, and the gate shows a failure floor that does not fall with d.
                if all(entered.get(q, -1) == cur["round"] for q in sup):
                    cands.append(([cur["rec"]], (x, y, cur["round"])))
                if i:
                    prv = arecs[i - 1]
                    cands.append(([prv["rec"], cur["rec"]], (x, y, cur["round"])))
                    # a check that shrank (or grew) since its last measurement: include the data qubits that
                    # left (or joined) its support if they were measured (prepared) in its basis in between
                    old_sup = set(op.tables[op.rounds[prv["round"]]][a][1])
                    diff = old_sup ^ set(sup)
                    extra = [
                        data_meas[(q, rr)]["rec"]
                        for q in diff
                        for rr in range(prv["round"] + 1, cur["round"] + 1)
                        if (q, rr) in data_meas and data_meas[(q, rr)]["basis"] == t
                    ]
                    if extra and len(extra) <= len(diff):
                        cands.append(([prv["rec"], cur["rec"]] + extra, (x, y, cur["round"])))
        # final-round check from data measurements
        last = arecs[-1]
        t, sup = op.tables[op.rounds[last["round"]]][a]
        outs = [
            data_meas[(q, rr)] for q in sup for rr in range(last["round"] + 1, R + 1) if (q, rr) in data_meas
        ]
        if outs and all(d["basis"] == t for d in outs) and len(outs) == len(sup):
            cands.append(([last["rec"]] + [d["rec"] for d in outs], (x, y, last["round"] + 1)))

    links = _merge_links(op, by_anc) if link_merges else []
    cands += links

    ref = c.compile_sampler(seed=1).sample(check_shots)

    def det(recs: list[int]) -> bool:
        v = np.bitwise_xor.reduce(ref[:, recs], axis=1)
        return bool((v == v[0]).all())

    kept: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    echelon: dict[int, int] = {}  # highest record -> reduced record set (GF(2)), to drop redundant detectors
    redundant = 0
    detectors: list[str] = []  # as text: Stim parses it far faster than it appends from Python
    for recs, coord in cands:
        key = tuple(sorted(recs))
        if key in seen or not det(recs):
            continue
        seen.add(key)
        v = 0
        for r_ in recs:
            v ^= 1 << r_
        while v:
            h = v.bit_length() - 1
            if h in echelon:
                v ^= echelon[h]
            else:
                echelon[h] = v
                break
        if not v:
            redundant += 1
            continue
        kept.append(recs)
        # Stim reports detectors and observables relative to the noiseless reference, so a deterministic -1
        # parity is as good as +1
        rec_text = " ".join(f"rec[{r_ - n_meas}]" for r_ in recs)
        detectors.append(f"DETECTOR({', '.join(repr(float(v_)) for v_ in coord)}) {rec_text}")
    c += stim.Circuit("\n".join(detectors))

    # ---------------------------------------------------------------- observables
    # Candidate terms: every row and column of every patch's data measured in one basis, the seam data on
    # every such line, and each merge's outcome (product of its new checks of the measured type in its
    # first round). Deterministic combinations are found by elimination over noiseless samples; each is
    # kept only if it is a genuine logical (some undetectable error flips it) and independent of those kept.
    terms = _candidate_terms(op, data_recs, anc_recs)
    obs_names: list[str] = []
    found: list[list[int]] = []
    ref2 = c.compile_sampler(seed=2).sample(len(terms) + 160)
    noisy_probe = None
    for combo in _deterministic_combos(ref2, terms):
        cnt: dict[int, int] = {}
        for i in combo:
            for r_ in terms[i][1]:
                cnt[r_] = cnt.get(r_, 0) ^ 1
        recs = sorted(r_ for r_, v in cnt.items() if v)
        if not recs:
            continue
        # A record set in the GF(2) span of the detectors and the observables already kept cannot be a new
        # logical: skip Stim's (slow) search for it. Only certain rejections are skipped this way.
        v = 0
        for r_ in recs:
            v ^= 1 << r_
        while v:
            h = v.bit_length() - 1
            if h not in echelon:
                break
            v ^= echelon[h]
        if not v:
            continue
        if noisy_probe is None:
            noisy_probe = _probe_circuit(c)
        if not _is_logical(noisy_probe, found + [recs], n_meas):
            continue
        found.append(recs)
        echelon[v.bit_length() - 1] = v
        obs_names.append("*".join(terms[i][0] for i in combo))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(r_ - n_meas) for r_ in recs], len(obs_names) - 1)

    report = {
        "candidates": len(cands),
        "detectors": c.num_detectors,
        "observables": obs_names,
        "observable_terms": len(terms),
        "redundant_detectors_dropped": redundant,
        "merge_links": sum(tuple(sorted(recs)) in seen for recs, _ in links),
        "rounds": R,
        "qubits": len(sites),
    }
    return CompiledOperation(
        c, basis, qi, {qi[s]: op.coordinates[s] for s in sites}, anc_recs, data_recs, R, obs_names, report
    )


def _merge_links(op: Operation, by_anc: dict[int, list[dict]]) -> list[tuple[list[int], tuple]]:
    """One candidate detector per pair of consecutive merges on the same table: their outcomes agree.

    Each new check gives a fresh random report when a merge is made again, but the product over the new checks
    is the joint parity itself, which separate rounds leave alone."""
    out = []
    for m in op.merges:
        earlier = [e for e in op.merges if e.table == m.table and e.rounds[1] <= m.rounds[0]]
        if not earlier:
            continue
        ends = (max(e.rounds[1] for e in earlier) - 1, m.rounds[0])
        new = [a for a, (t, _s) in op.tables[m.table].items() if a in op.merge_only and t == m.measured_type]
        recs = [r["rec"] for a in new for r in by_anc[a] if r["round"] in ends]
        x, y = np.mean([op.coordinates[a] for a in new], axis=0)
        out.append((recs, (float(x), float(y), m.rounds[0])))
    return out


def _candidate_terms(
    op: Operation, data_recs: list[dict], anc_recs: list[dict]
) -> list[tuple[str, list[int]]]:
    terms: list[tuple[str, list[int]]] = []
    groups: dict[tuple[str, str], list[dict]] = {}
    for d_ in data_recs:
        groups.setdefault((op.region[d_["site"]], d_["basis"]), []).append(d_)
    for (reg, b), ds in sorted(groups.items()):
        axis = 1 if b == "Z" else 0  # Z logicals are rows (fixed y), X logicals columns (fixed x)
        for v in sorted({op.coordinates[d_["site"]][axis] for d_ in ds}):
            recs = [d_["rec"] for d_ in ds if op.coordinates[d_["site"]][axis] == v]
            terms.append((f"{b}{'row' if b == 'Z' else 'col'}_{reg}@{v}", recs))
    for m in op.merges:
        if not m.in_frame:
            continue
        first = m.rounds[0]
        recs = [
            a["rec"]
            for a in anc_recs
            if a["round"] == first
            and a["site"] in op.merge_only
            and op.tables[m.table][a["site"]][0] == m.measured_type
        ]
        if recs:
            terms.append((f"outcome_{m.name}", recs))
    return terms


def _deterministic_combos(samples: np.ndarray, terms: list[tuple[str, list[int]]]):
    """Minimal-ish GF(2) dependencies among the terms' parities over noiseless samples (one per dependent term)."""
    cols = []
    for _name, recs in terms:
        v = np.bitwise_xor.reduce(samples[:, recs], axis=1)
        v = v ^ v[0]
        cols.append(int("".join("1" if b else "0" for b in v), 2))
    piv: dict[int, tuple[int, int]] = {}
    out = []
    for i, v in enumerate(cols):
        mask = 1 << i
        while v:
            h = v.bit_length() - 1
            if h in piv:
                v ^= piv[h][0]
                mask ^= piv[h][1]
            else:
                piv[h] = (v, mask)
                break
        if v == 0:
            out.append([k for k in range(len(terms)) if mask >> k & 1])
    return sorted(out, key=len)


def _probe_circuit(c):
    """A weakly noisy copy (uniform depolarizing after every gate) used only to test observables."""
    import stim  # noqa: PLC0415

    lines = []
    for inst in c.flattened():
        text = str(inst)
        gate, _, targets = text.partition(" ")
        if gate in ("M", "MX"):
            text = f"{gate}(0.001) {targets}"
        lines.append(text)
        if gate == "CX":
            lines.append(f"DEPOLARIZE2(0.001) {targets}")
        elif gate in ("R", "RX", "H"):
            lines.append(f"DEPOLARIZE1(0.001) {targets}")
    return stim.Circuit("\n".join(lines))


def _is_logical(probe, obs: list[list[int]], n_meas: int) -> bool:
    """True if the last record set is a genuine logical, independent of the detectors and of the earlier
    observables: with the earlier observables added as detectors and the candidate as the only observable,
    some set of errors flips the candidate while firing no detector. A product of stabilizers (or of
    earlier observables) has no such error, and Stim's search fails."""
    import stim  # noqa: PLC0415

    c = probe.copy()
    for other in obs[:-1]:
        c.append("DETECTOR", [stim.target_rec(r - n_meas) for r in other])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(r - n_meas) for r in obs[-1]], 0)
    try:
        dem = c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        return len(dem.shortest_graphlike_error()) > 0
    except ValueError:
        return False


def _data_basis(op: Operation, q: int, merge, basis: str, override: dict) -> str:
    if q in op.merge_only and merge is not None:
        return OPPOSITE[merge.measured_type]
    return override.get(op.region[q], basis)


def _in_span(v: list[int], basis_vecs: list[list[int]], n: int) -> bool:
    """Whether the record set v is a GF(2) combination of the given record sets."""
    from ..hal_rise.gf2 import rank  # noqa: PLC0415

    if not basis_vecs:
        return False
    m = np.zeros((len(basis_vecs) + 1, n), np.uint8)
    for i, b in enumerate(basis_vecs):
        m[i, b] = 1
    m[-1, v] = 1
    return rank(m) == rank(m[:-1])
