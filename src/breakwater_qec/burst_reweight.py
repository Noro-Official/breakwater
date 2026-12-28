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
from functools import lru_cache

import numpy as np

from .matchability import report
from .stim_burst import MEASUREMENTS, Burst, _coords, _unrolled, check_qubits, detector_time

PROBE_P = 1e-9
KINDS = ("depol", "phase", "meas")


def probe_circuit(circuit, ticks_per_round: int | None = None):
    """The circuit with a tagged tiny error wherever add_burst can add one; tags read 'bw:<kind>:<round>:<layer>'.

    Layer 0 is the start of the round, layer 1 any TICK inside it (`round_layers`)."""
    import stim

    xy = _coords(circuit)
    qubits = sorted(xy)
    out = stim.Circuit()
    from .stim_burst import round_layers, round_plan

    def round_probes(r: int, layer: int):
        out.append(stim.CircuitInstruction("DEPOLARIZE1", qubits, [PROBE_P], tag=f"bw:depol:{r}:{layer}"))
        out.append(stim.CircuitInstruction("Z_ERROR", qubits, [PROBE_P], tag=f"bw:phase:{r}:{layer}"))

    _, flat, starts, current = round_plan(circuit, ticks_per_round)
    inner, _ = round_layers(flat, starts)
    for i, inst in enumerate(flat):
        if i in starts:
            round_probes(starts[i], 0)
        if i in inner:
            round_probes(inner[i], 1)
        flip = MEASUREMENTS.get(inst.name)
        if flip is not None:
            qs = [t.value for t in inst.targets_copy() if t.is_qubit_target and t.value in xy]
            if qs:
                out.append(
                    stim.CircuitInstruction(f"{flip}_ERROR", qs, [PROBE_P], tag=f"bw:meas:{current[i]}:0")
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

    def __init__(
        self,
        circuit,
        ticks_per_round: int | None = None,
        allow_missing_coords: bool = False,
        on_unmatchable: str = "raise",
    ):
        import scipy.sparse as sp

        from .stim_burst import UNSUPPORTED_MEASUREMENTS, check_circuit, round_layers, round_plan

        check_circuit(circuit, (), allow_missing_coords)
        self.checks = check_qubits(circuit)
        self.unsupported_measurements = sorted(
            {i.name for i in _unrolled(circuit) if i.name in UNSUPPORTED_MEASUREMENTS}
        )
        self.circuit = circuit
        self.on_unmatchable = on_unmatchable
        self.num_detectors, self.num_observables = circuit.num_detectors, circuit.num_observables
        xy = _coords(circuit)
        probe = probe_circuit(circuit, ticks_per_round)
        sym_index: dict[tuple, int] = {}

        def sid(s):
            if s not in sym_index:
                sym_index[s] = len(sym_index)
            return sym_index[s]

        # 1. tagged locations -> symptoms
        loc_sym, loc_kind, loc_q, loc_r, loc_pauli, loc_layer = [], [], [], [], [], []
        for ex in probe.explain_detector_error_model_errors(reduce_to_one_representative_error=False):
            s = sid(_symptom(ex.dem_error_terms))
            for loc in ex.circuit_error_locations:
                tag = loc.noise_tag or ""
                if not tag.startswith("bw:"):
                    continue
                _, kind, r, layer = tag.split(":")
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
                loc_layer.append(int(layer))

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
        self._assemble(unit_full, unit_comps, quiet_log)
        keep_a = np.array(keep, int)
        qs = np.array(loc_q, int)[keep_a] if len(keep_a) else np.zeros(0, int)
        self.loc_kind = np.array(loc_kind, int)[keep_a] if len(keep_a) else np.zeros(0, int)
        self.loc_r = np.array(loc_r, float)[keep_a] if len(keep_a) else np.zeros(0)
        self.loc_xy = np.array([xy[q] for q in qs], float).reshape(-1, 2)
        self.loc_q = qs
        self.loc_pauli = np.array(loc_pauli)[keep_a] if len(keep_a) else np.zeros(0, str)
        _, flat, starts, _ = round_plan(circuit, ticks_per_round)
        layers = round_layers(flat, starts)[1]
        self.loc_layer = np.array(loc_layer, int)[keep_a] if len(keep_a) else np.zeros(0, int)
        self.loc_layers = np.array([layers.get(int(r), 1) for r in self.loc_r], float)
        self.L2U = sp.csr_matrix(
            (np.ones(len(loc_unit)), (np.arange(len(loc_unit)), loc_unit)),
            shape=(len(loc_unit), self.n_units),
        )
        self._u2l = self.L2U.T.tocsr()
        self.n_locations = len(loc_unit)

    def _assemble(self, unit_full: list[tuple], unit_comps: list[tuple], quiet_log: dict[int, float]):
        """The sparse maps between units, edges and detectors, shared by circuit and error-model inputs."""
        import scipy.sparse as sp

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
        self.E2U = self.U2E.T.tocsr()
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
        self.n_units, self.n_edges = n_unit, n_edge
        self.unit_full, self.unit_comps = unit_full, unit_comps
        self._dem_text: list[str] | None = None
        self._graphlike: np.ndarray | None = None

    # --- the quiet model as a source of shots and coordinates ----------------------------------------------

    def sample_quiet(self, shots: int, seed: int) -> np.ndarray:
        """Burst-free detection events, for calibrating a decision threshold."""
        return self.circuit.compile_detector_sampler(seed=seed).sample(shots)

    def positions(self) -> np.ndarray:
        """Coordinates spanned by the model (its qubits), used to lay out candidate impact points."""
        return np.array(
            [
                c[:2] if len(c) > 1 else (c[0], 0.0)
                for c in self.circuit.get_final_qubit_coordinates().values()
            ],
            float,
        )

    def rounds(self) -> int:
        t = [detector_time(c) for c in self.circuit.get_detector_coordinates().values() if len(c)]
        return int(max(t) - min(t)) + 1 if t else 1

    # --- per burst -----------------------------------------------------------------------------------------

    def location_shares(self, burst: Burst) -> np.ndarray:
        """The share of its round's error that each location gets (`Burst.through_round`); 1 for readout flips."""
        through = burst.through_round or 0.0
        even = through / self.loc_layers
        share = np.where(self.loc_layer == 0, 1 - through + even, even)
        return np.where(self.loc_kind == 2, 1.0, share)

    def location_probabilities(self, burst: Burst) -> np.ndarray:
        """Each location's error probability if it got its round's whole error (see `location_shares`)."""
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
        if burst.checks_only:
            p[me] = np.where(np.isin(self.loc_q[me], list(self.checks)), p[me], 0.0)
        p[p < burst.cutoff / 4] = 0.0
        return p

    def symptom_log(self, burst: Burst | None) -> np.ndarray:
        """log(1 - 2 p) of every unit (symptom and decomposition) with the burst added (quiet if None)."""
        if burst is None:
            return self.quiet_log.copy()
        p = np.clip(self.location_probabilities(burst), 0, 0.5 - 1e-12)
        return self.quiet_log + self._u2l @ (self.location_shares(burst) * np.log1p(-2 * p))

    def detectors_from(self, logs: np.ndarray) -> np.ndarray:
        """Each detector's firing probability, from `symptom_log`."""
        return np.clip((1 - np.exp(self.D2U @ logs)) / 2, 1e-12, 0.5 - 1e-12)

    def edges_from(self, logs: np.ndarray) -> np.ndarray:
        """Each matching edge's probability, from `symptom_log`."""
        return np.clip((1 - np.exp(self.E2U @ logs)) / 2, 1e-15, 0.5 - 1e-12)

    def detector_probabilities(self, burst: Burst | None) -> np.ndarray:
        return self.detectors_from(self.symptom_log(burst))

    def edge_probabilities(self, burst: Burst | None) -> np.ndarray:
        return self.edges_from(self.symptom_log(burst))

    def unit_probabilities(self, burst: Burst | None) -> np.ndarray:
        """Probability of every unit of the error model, with the burst added.

        A unit is one symptom of the circuit's detector error model together with its graph-like
        decomposition.

        Parameters
        ----------
        burst : Burst or None
            The burst to add; None gives the quiet model.

        Returns
        -------
        numpy.ndarray
            One probability per unit, in [0, 1/2].
        """
        return np.clip((1 - np.exp(self.symptom_log(burst))) / 2, 0.0, 0.5)

    def _graphlike_units(self) -> np.ndarray:
        """Units whose decomposition is graph-like (every component has one or two detectors); the others
        (Stim's decomposition failures, undetectable parts) are left out of the exported model, as matching
        cannot use them."""
        if self._graphlike is None:
            self._graphlike = np.array(
                [all(1 <= len(dets) <= 2 for dets, _ in comps) for comps in self.unit_comps], bool
            )
        return self._graphlike

    def unmatchable_probability(self, burst: Burst | None) -> tuple[float, float]:
        """(dropped, total): summed probability of the errors matching cannot use, and of all errors."""
        p = self.unit_probabilities(burst)
        return float(p[~self._graphlike_units()].sum()), float(p.sum())

    def _unit_targets(self) -> list[str]:
        if self._dem_text is None:
            out = []
            for comps in self.unit_comps:
                parts = []
                for dets, obs in comps:
                    parts.append(" ".join([*(f"D{d}" for d in dets), *(f"L{o}" for o in obs)]))
                out.append(" ^ ".join(pt for pt in parts if pt))
            self._dem_text = out
        return self._dem_text

    def detector_error_model(
        self, burst: Burst | None, min_probability: float = 1e-15, graphlike_only: bool = True
    ):
        """The reweighted detector error model, decomposed for correlated matching.

        One error per unit, with its graph-like components separated by ``^``, which is the form
        PyMatching's correlated matching needs.

        Parameters
        ----------
        burst : Burst or None
            The burst to add; None gives the quiet model.
        min_probability : float, optional
            Units at or below this probability are left out.
        graphlike_only : bool, optional
            True (the default, for decoding) leaves out errors matching cannot use: undecomposable
            hyperedges and components with no detector (undetectable logical errors). Pass False for a model
            to sample from, which keeps every error.

        Returns
        -------
        stim.DetectorErrorModel
        """
        import stim

        p = self.unit_probabilities(burst)
        text = self._unit_targets()
        keep = p > min_probability
        if graphlike_only:
            keep &= self._graphlike_units()
        lines = [
            f"error({pi:.15g}) {text[i]}"
            for i, pi in zip(np.nonzero(keep)[0].tolist(), np.minimum(p[keep], 0.5).tolist(), strict=True)
            if text[i]
        ]
        lines.append(f"detector D{self.num_detectors - 1}" if self.num_detectors else "")
        lines += [f"logical_observable L{o}" for o in range(self.num_observables)]
        return stim.DetectorErrorModel("\n".join(x for x in lines if x))

    def hyperedges(self, burst: Burst | None) -> tuple[list[tuple], np.ndarray]:
        """Every distinct symptom (detectors, observables) with its probability, not split for matching."""
        logs: dict[tuple, float] = {}
        for full, v in zip(self.unit_full, self.symptom_log(burst), strict=True):
            logs[full] = logs.get(full, 0.0) + float(v)
        return list(logs), (1 - np.exp(np.array(list(logs.values())))) / 2

    def hyperedge_model(self, burst: Burst | None, min_probability: float = 1e-15):
        """The reweighted `stim.DetectorErrorModel` with whole errors, for decoders that accept hyperedges."""
        import stim

        lines = [
            f"error({min(p, 0.5):.17g}) " + " ".join([*(f"D{d}" for d in dets), *(f"L{o}" for o in obs)])
            for (dets, obs), p in zip(*self.hyperedges(burst), strict=True)
            if p > min_probability and (dets or obs)
        ]
        if self.num_detectors:
            lines.append(f"detector D{self.num_detectors - 1}")
        lines += [f"logical_observable L{o}" for o in range(self.num_observables)]
        return stim.DetectorErrorModel("\n".join(lines))

    def decoder(self, burst: Burst | None, decoder="matching", correlated: bool = True):
        """A decoder for this model with the burst added: matching, or any engine in `engines`."""
        if decoder == "matching":
            return self.matching(burst, correlated=correlated)
        from .engines import build

        return build(decoder, self.hyperedge_model(burst))

    def matching(self, burst: Burst | None, correlated: bool = False):
        """A matcher for the circuit with the burst added.

        Parameters
        ----------
        burst : Burst or None
            The burst to add; None gives the quiet matcher.
        correlated : bool, optional
            Use PyMatching's correlated matching (PyMatching >= 2.3, the decoder PACER V14 uses), built
            from `detector_error_model(burst)`.

        Returns
        -------
        pymatching.Matching
            With ``correlated=True``, one whose decode calls use the correlations by default.
        """
        import pymatching

        report(*self.unmatchable_probability(burst), self.on_unmatchable)
        if correlated:
            return correlated_matching(self.detector_error_model(burst))
        p = self.edge_probabilities(burst)
        return pymatching.Matching.from_check_matrix(
            self.edges.H,
            weights=np.log((1 - p) / p),
            faults_matrix=self.edges.O,
            use_virtual_boundary_node=True,
        )


def graphlike(dem):
    """Drop the errors that matching cannot use from a detector error model.

    An error is dropped if any of its components has no detector or more than two. PyMatching's correlated
    matching refuses such errors, and uncorrelated matching ignores them anyway. Use the result for
    decoding only: it no longer contains undetectable logical errors, so it is wrong for sampling.

    Parameters
    ----------
    dem : stim.DetectorErrorModel
        A decomposed detector error model.

    Returns
    -------
    tuple of (stim.DetectorErrorModel, float)
        The filtered model (flattened) and the total probability of the dropped errors.
    """
    import stim

    out = stim.DetectorErrorModel()
    dropped = 0.0
    for inst in dem.flattened():
        if inst.type == "error":
            comps, cur = [], 0
            for t in inst.targets_copy():
                if t.is_separator():
                    comps.append(cur)
                    cur = 0
                elif t.is_relative_detector_id():
                    cur += 1
            comps.append(cur)
            if max(comps) > 2 or min(comps) == 0:
                dropped += inst.args_copy()[0]
                continue
        out.append(inst)
    return out, dropped


@lru_cache(maxsize=1)
def _correlated_class():
    import pymatching

    class CorrelatedMatching(pymatching.Matching):
        """A `pymatching.Matching` whose `decode` and `decode_batch` use correlations unless told not to."""

        def decode_batch(self, shots, **kw):
            kw.setdefault("enable_correlations", True)
            return super().decode_batch(shots, **kw)

        def decode(self, syndrome, **kw):
            kw.setdefault("enable_correlations", True)
            return super().decode(syndrome, **kw)

    return CorrelatedMatching


def correlated_matching(dem):
    """PyMatching's correlated matching for a decomposed error model, as a `pymatching.Matching` subclass."""
    import pymatching

    try:
        m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
    except TypeError as e:  # PyMatching < 2.3
        raise ImportError("correlated matching needs pymatching >= 2.3; pass correlated=False") from e
    m.__class__ = _correlated_class()
    return m
