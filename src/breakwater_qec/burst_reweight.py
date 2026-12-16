"""Fast burst models for a fixed circuit: map burst locations to error-model edges once, then reweight.

Building a detector error model for every candidate burst is what makes burst-aware decoding slow. This
module does the expensive part once per circuit:

1. Probe. A copy of the circuit gets a tiny, tagged error at every place `stim_burst.add_burst` can put one
   (each qubit at each round start: X, Y, Z from depolarising and Z from phase; each measurement in a
   round: a flip). Stim's `explain_detector_error_model_errors` then says which symptom (set of detectors
   and observables flipped) each tagged location produces.
2. Decompose. The probe circuit's decomposed error model gives each symptom's graph-like components (edges
   with at most two detectors), the form matching uses.

For a burst, every location's probability follows from its strength, so each symptom's probability is the
XOR-combination of its quiet probability and its burst locations' probabilities. Each edge's probability
is the XOR-combination of the symptoms it belongs to, the same merging PyMatching applies to a decomposed
error model. These are a few sparse matrix products in log space. A matcher is then built straight from
the check matrix. No error model is rebuilt per burst.

`BurstModel.matching(burst)` matches what `add_burst` followed by a full error-model build gives, up to
Stim's treatment of DEPOLARIZE1 as three independent Pauli errors (tested), and is orders of magnitude
faster per burst. Depolarising errors are converted to independent X, Y, Z channels exactly as Stim does,
q = (1 - sqrt(1 - 4p/3)) / 2 each.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .stim_burst import MEASUREMENTS, Burst, _coords, _unrolled

PROBE_P = 1e-9
KINDS = ("depol", "phase", "meas")


def probe_circuit(circuit, ticks_per_round: int | None = None):
    """The circuit with a tagged tiny error wherever add_burst can add one; tags read 'bw:<kind>:<round>'."""
    import stim

    xy = _coords(circuit)
    qubits = sorted(xy)
    out = stim.Circuit()
    from .stim_burst import round_plan

    def round_probes(r: int):
        out.append(stim.CircuitInstruction("DEPOLARIZE1", qubits, [PROBE_P], tag=f"bw:depol:{r}"))
        out.append(stim.CircuitInstruction("Z_ERROR", qubits, [PROBE_P], tag=f"bw:phase:{r}"))

    _, flat, starts, current = round_plan(circuit, ticks_per_round)
    for i, inst in enumerate(flat):
        if i in starts:
            round_probes(starts[i])
        flip = MEASUREMENTS.get(inst.name)
        if flip is not None:
            qs = [t.value for t in inst.targets_copy() if t.is_qubit_target and t.value in xy]
            if qs:
                out.append(
                    stim.CircuitInstruction(f"{flip}_ERROR", qs, [PROBE_P], tag=f"bw:meas:{current[i]}")
                )
        out.append(inst)
    return out


def _symptom(terms) -> tuple[tuple[int, ...], tuple[int, ...]]:
    d: set[int] = set()
    o: set[int] = set()
    for t in terms:
        tg = t.dem_target if hasattr(t, "dem_target") else t
        if tg.is_relative_detector_id():
            d ^= {tg.val}
        elif tg.is_logical_observable_id():
            o ^= {tg.val}
    return tuple(sorted(d)), tuple(sorted(o))


@dataclass
class _Edges:
    H: object  # detectors x edges (scipy sparse, at most two detectors per edge)
    O: object  # observables x edges


class BurstModel:
    """Everything needed to turn a burst into a matcher or detector firing probabilities, for one circuit."""

    def __init__(self, circuit, ticks_per_round: int | None = None, allow_missing_coords: bool = False):
        import scipy.sparse as sp

        from .stim_burst import UNSUPPORTED_MEASUREMENTS, check_circuit

        check_circuit(circuit, (), allow_missing_coords)
        self.unsupported_measurements = sorted(
            {i.name for i in _unrolled(circuit) if i.name in UNSUPPORTED_MEASUREMENTS}
        )
        self.circuit = circuit
        self.num_detectors, self.num_observables = circuit.num_detectors, circuit.num_observables
        xy = _coords(circuit)
        probe = probe_circuit(circuit, ticks_per_round)
        sym_index: dict[tuple, int] = {}

        def sid(s):
            if s not in sym_index:
                sym_index[s] = len(sym_index)
            return sym_index[s]

        # 1. tagged locations -> symptoms
        loc_sym, loc_kind, loc_q, loc_r, loc_pauli = [], [], [], [], []
        for ex in probe.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
            s = sid(_symptom(ex.dem_error_terms))
            for loc in ex.circuit_error_locations:
                tag = loc.noise_tag or ""
                if not tag.startswith("bw:"):
                    continue
                _, kind, r = tag.split(":")
                if not loc.flipped_pauli_product:  # (a measurement-result flip; probes are Pauli errors)
                    continue
                gt = loc.flipped_pauli_product[
                    0
                ].gate_target  # a flip probe is an X or Z error before the measurement
                q = gt.value
                pauli = "M" if kind == "meas" else "X" if gt.is_x_target else "Y" if gt.is_y_target else "Z"
                if q is None or q not in xy:
                    continue
                loc_sym.append(s)
                loc_kind.append(KINDS.index(kind))
                loc_q.append(q)
                loc_r.append(int(r))
                loc_pauli.append(pauli)

        # 2. units: one per (full symptom, graph-like components). Quiet units come from the quiet circuit's own
        #    decomposed model, so quiet matching is exactly PyMatching's; symptoms only bursts produce take
        #    their decomposition from the probe's model. Stim decomposes using the edges a model contains, so
        #    the two models may split the same hyperedge differently.
        def parts_of(inst):
            parts, cur = [], []
            for t in inst.targets_copy():
                if t.is_separator():
                    parts.append(cur)
                    cur = []
                else:
                    cur.append(t)
            parts.append(cur)
            return tuple(_symptom(pt) for pt in parts)

        unit_index: dict[tuple, int] = {}
        unit_full: list[tuple] = []
        unit_comps: list[tuple] = []
        quiet_log: dict[int, float] = {}
        sym_unit: dict[tuple, int] = {}

        def uid(full, comps):
            key = (full, comps)
            if key not in unit_index:
                unit_index[key] = len(unit_full)
                unit_full.append(full)
                unit_comps.append(comps)
            return unit_index[key]

        for inst in circuit.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        ).flattened():
            if inst.type != "error":
                continue
            full = _symptom(inst.targets_copy())
            u = uid(full, parts_of(inst))
            p = min(float(inst.args_copy()[0]), 0.5 - 1e-15)
            quiet_log[u] = quiet_log.get(u, 0.0) + math.log1p(-2 * p)
            sym_unit.setdefault(full, u)
        for inst in probe.detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        ).flattened():
            if inst.type == "error":
                full = _symptom(inst.targets_copy())
                if full not in sym_unit:
                    sym_unit[full] = uid(full, parts_of(inst))
        syms = list(sym_index)
        loc_unit = []
        keep = []
        for i, sidx in enumerate(loc_sym):
            full = syms[sidx]
            if full not in sym_unit:
                if not full[0] or len(full[0]) > 2:
                    continue
                sym_unit[full] = uid(full, (full,))
            loc_unit.append(sym_unit[full])
            keep.append(i)
        keep_a = np.array(keep, int)
        n_unit = len(unit_full)
        edge_index: dict[tuple, int] = {}
        rows, cols = [], []
        for u, comps in enumerate(unit_comps):
            for c in comps:
                if not c[0] or len(c[0]) > 2:
                    continue
                e = edge_index.setdefault(c, len(edge_index))
                rows.append(u)
                cols.append(e)
        n_edge = len(edge_index)
        self.U2E = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_unit, n_edge))
        er, ec, orr, oc = [], [], [], []
        for (dets, obs), e in edge_index.items():
            for d in dets:
                er.append(d)
                ec.append(e)
            for o in obs:
                orr.append(o)
                oc.append(e)
        self.edges = _Edges(
            sp.csc_matrix((np.ones(len(er), np.uint8), (er, ec)), shape=(self.num_detectors, n_edge)),
            sp.csc_matrix((np.ones(len(orr), np.uint8), (orr, oc)), shape=(self.num_observables, n_edge)),
        )
        dr, dc = [], []
        for u, (dets, _) in enumerate(unit_full):
            for d in dets:
                dr.append(d)
                dc.append(u)
        self.D2U = sp.csr_matrix((np.ones(len(dr)), (dr, dc)), shape=(self.num_detectors, n_unit))
        self.quiet_log = np.zeros(n_unit)
        for u, v in quiet_log.items():
            self.quiet_log[u] = v
        qs = np.array(loc_q, int)[keep_a] if len(keep_a) else np.zeros(0, int)
        self.loc_kind = np.array(loc_kind, int)[keep_a] if len(keep_a) else np.zeros(0, int)
        self.loc_r = np.array(loc_r, float)[keep_a] if len(keep_a) else np.zeros(0)
        self.loc_xy = np.array([xy[q] for q in qs], float).reshape(-1, 2)
        self.loc_q = qs
        self.loc_pauli = np.array(loc_pauli)[keep_a] if len(keep_a) else np.zeros(0, str)
        self.L2U = sp.csr_matrix(
            (np.ones(len(loc_unit)), (np.arange(len(loc_unit)), loc_unit)), shape=(len(loc_unit), n_unit)
        )
        self.n_units, self.n_edges, self.n_locations = n_unit, n_edge, len(loc_unit)

    # --- per burst -----------------------------------------------------------------------------------------

    def location_probabilities(self, burst: Burst) -> np.ndarray:
        if burst.p_meas > 0 and self.unsupported_measurements:
            raise ValueError(f"readout flips are not modelled for {', '.join(self.unsupported_measurements)}")
        dt = self.loc_r - burst.onset
        live = (dt >= 0) & (dt < burst.duration)
        t = np.where(live, dt, 0.0)
        L = (
            burst.length
            if burst.length_final is None
            else burst.length_final - (burst.length_final - burst.length) * np.exp(-t / burst.spread_tau)
        )
        tau = np.where(
            (self.loc_kind == 1) & (burst.tau_phase is not None),
            burst.tau_phase if burst.tau_phase is not None else burst.tau,
            burst.tau,
        )
        s = np.where(
            live, np.exp(-np.hypot(*(self.loc_xy - [burst.x, burst.y]).T) / L) * np.exp(-t / tau), 0.0
        )
        f = (
            np.where(np.isin(self.loc_q, list(burst.protected)), burst.protection_factor, 1.0)
            if burst.protected
            else np.ones(len(s))
        )
        p = np.zeros(len(s))
        dep = self.loc_kind == 0
        if burst.relax_model == "depolarizing":
            pd = np.minimum(0.75, burst.p_depol * s[dep] * f[dep])
            # DEPOLARIZE1(p) as three independent X, Y, Z channels, the way Stim's error model represents it
            p[dep] = 0.5 - 0.5 * np.sqrt(np.clip(1 - 4 * pd / 3, 0, 1))
        else:
            # Pauli twirl of amplitude damping, as independent X, Y, Z channels with the same eigenvalues
            g = np.clip(burst.p_depol * s[dep] * f[dep], 0, 1)
            px = py = g / 4
            pz = (1 - np.sqrt(1 - g)) / 2 - g / 4
            lx, ly, lz = 1 - 2 * (py + pz), 1 - 2 * (px + pz), 1 - 2 * (px + py)
            lx, ly, lz = (np.maximum(v, 1e-12) for v in (lx, ly, lz))
            q = {
                "X": (1 - np.sqrt(ly * lz / lx)) / 2,
                "Y": (1 - np.sqrt(lx * lz / ly)) / 2,
                "Z": (1 - np.sqrt(lx * ly / lz)) / 2,
            }
            pa = self.loc_pauli[dep]
            p[dep] = np.select([pa == "X", pa == "Y", pa == "Z"], [q["X"], q["Y"], q["Z"]], 0.0)
        ph = self.loc_kind == 1
        p[ph] = np.minimum(0.5, burst.p_phase * s[ph])
        me = self.loc_kind == 2
        p[me] = np.minimum(0.5, burst.p_meas * s[me] * f[me])
        p[p < burst.cutoff / 4] = 0.0
        return p

    def symptom_log(self, burst: Burst | None) -> np.ndarray:
        """log(1 - 2 p) of every unit (symptom and decomposition) with the burst added (quiet if None)."""
        if burst is None:
            return self.quiet_log.copy()
        p = np.clip(self.location_probabilities(burst), 0, 0.5 - 1e-12)
        return self.quiet_log + self.L2U.T @ np.log1p(-2 * p)

    def detector_probabilities(self, burst: Burst | None) -> np.ndarray:
        return np.clip((1 - np.exp(self.D2U @ self.symptom_log(burst))) / 2, 1e-12, 0.5 - 1e-12)

    def edge_probabilities(self, burst: Burst | None) -> np.ndarray:
        return np.clip((1 - np.exp(self.U2E.T @ self.symptom_log(burst))) / 2, 1e-15, 0.5 - 1e-12)

    def matching(self, burst: Burst | None):
        import pymatching

        p = self.edge_probabilities(burst)
        return pymatching.Matching.from_check_matrix(
            self.edges.H,
            weights=np.log((1 - p) / p),
            faults_matrix=self.edges.O,
            use_virtual_boundary_node=True,
        )
