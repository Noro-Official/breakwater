"""A compiled decoder that works round by round, while a burst is happening.

`WindowedDecoder` reads detection events one round at a time. It keeps a running score of every candidate
burst, and each time a window of rounds is complete it picks the weights of the best-supported burst (or
the quiet ones), decodes the window with weighted union-find, commits the corrections in the window's oldest
rounds, and moves on. It never needs the end of the shot before it acts, unlike `BurstAwareDecoder`.

    dec = WindowedDecoder(circuit, preset="willow_repetition_2024_fit", p_depol=0.05)
    predictions = dec.decode_batch(shots)            # whole shots, for simulation studies

    dec.reset()                                      # or live
    for events in rounds:                            # each: the round's detectors, in dec.round_detectors[r]
        done = dec.push(events)                      # None, or a Commit when a window closes
    dec.observables                                  # the logical flips committed so far

Union-find trades accuracy for speed: it is less accurate than PyMatching on the same model. docs/DECODERS.md
has measured accuracy and timing for both. It is a software reference, not a hardware decoder.

The core is C (`_core.c`), built when the package is installed. Without a compiler the rest of Breakwater
installs and works, and this module raises an ImportError that says what is missing.
"""

from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np

from .burst_decode import Candidate, alarm_threshold, candidate_grid, default_candidates, default_templates
from .burst_presets import has_strength, resolve
from .drop_in import DEFAULT_DECODER_STRENGTH, DEFAULT_SWITCH_RATE, _as_bursts, burst_model, load
from .evidence import SCALE
from .matchability import report
from .stim_burst import detector_time, for_search


class Commit(NamedTuple):
    """What closing one window decided."""

    flips: np.ndarray  # logical flips committed by this window
    burst: Candidate | None  # the burst assumed, or None for the quiet model


def _core():
    try:
        from . import _core
    except ImportError as e:
        raise ImportError(
            "the compiled decoder is missing from this installation; reinstall breakwater-qec from a wheel, "
            "or from source with a C compiler available"
        ) from e
    return _core


def quantised(p: np.ndarray) -> np.ndarray:
    """Matching weights log((1 - p) / p) as positive integers."""
    p = np.clip(p, 1e-15, 0.5)
    return np.maximum(1, np.rint(2 * SCALE * np.log((1 - p) / p))).astype(np.int32)


def edge_arrays(model, rank) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The matching graph as the compiled core reads it, with detector d renumbered to rank[d]: each edge's two
    ends (-1 for the boundary), and for each detector the edges that touch it (offsets, then edge numbers)."""
    H = model.edges.H.tocsc()
    ne, nd = model.n_edges, model.num_detectors
    count = np.diff(H.indptr)
    ends = np.asarray(rank, np.int32)[H.indices]
    first = ends[H.indptr[:-1]]
    second = np.where(count > 1, ends[np.minimum(H.indptr[:-1] + 1, max(len(ends) - 1, 0))], first)
    ea = np.minimum(first, second).astype(np.int32)
    eb = np.where(count > 1, np.maximum(first, second), -1).astype(np.int32)
    both = np.concatenate([ea, eb[eb >= 0]])
    ids = np.concatenate([np.arange(ne), np.nonzero(eb >= 0)[0]])
    inc = ids[np.argsort(both, kind="stable")].astype(np.int32)
    start = np.concatenate([[0], np.cumsum(np.bincount(both, minlength=nd))]).astype(np.int32)
    return ea, eb, start, inc


class WindowedDecoder:
    """Burst-aware sliding-window decoding of a circuit or detector error model that matching can represent.

    Parameters
    ----------
    source : stim.Circuit or stim.DetectorErrorModel
        The burst-free circuit (or model). Detectors need a time coordinate, and there can be at most 64
        logical observables.
    preset, burst
        The kind of burst to expect, as for `BurstAwareDecoder`. With neither, it searches a range of bursts.
    aware : bool
        False gives a plain windowed decoder that knows nothing about bursts.
    window, commit : int, optional
        Rounds decoded together, and rounds committed each time. By default about 2 d rounds for a
        distance-d surface code (estimated from the number of detectors per round), and half of that.
    correlated : bool
        Use a second pass that exploits errors seen by both check types (on by default).
    quiet_switch_rate : float
        Largest share of burst-free shots that may use burst weights in any window.
    """

    def __init__(
        self,
        source,
        preset=None,
        *,
        burst=None,
        aware: bool = True,
        window: int | None = None,
        commit: int | None = None,
        correlated: bool = True,
        quiet_switch_rate: float = DEFAULT_SWITCH_RATE,
        calibration_shots: int = 20_000,
        threshold: float | None = None,
        seed: int = 1,
        candidates: list[Candidate] | None = None,
        grid: dict | None = None,
        ticks_per_round: int | None = None,
        on_unmatchable: str = "raise",
        **preset_options,
    ):
        core = _core()
        source = load(source)
        model = burst_model(source, ticks_per_round, on_unmatchable)
        self.num_detectors, self.num_observables = model.num_detectors, model.num_observables
        if self.num_observables > 64:
            raise ValueError("WindowedDecoder supports at most 64 logical observables")
        self._order(source)
        bursts: list = [None]
        self.candidates: list[Candidate] = []
        if preset is not None or burst is not None:
            if preset is not None and not {"p_depol", "p_phase", "p_meas"} & set(preset_options):
                if not has_strength(resolve(preset)):
                    preset_options["p_depol"] = DEFAULT_DECODER_STRENGTH
            (template,) = _as_bursts(source, preset, burst, None, None, preset_options)
            templates = [for_search(template)]
        else:
            if preset_options:
                raise TypeError(f"options {sorted(preset_options)} need preset= or burst=")
            templates = default_templates(model) if aware else []
        if candidates is not None:
            self.candidates = candidates
        elif aware and preset is None and burst is None and not grid:
            self.candidates = default_candidates(model, templates)
        else:
            self.candidates = [
                replace(c, kind=i)
                for i, t in enumerate(templates)
                for c in candidate_grid(model, t, **(grid or {}))
            ]
        bursts += [replace(templates[c.kind], x=c.x, y=c.y, onset=c.onset) for c in self.candidates]
        # every candidate: one that lies outside the shot raises no errors and would hide the others'
        dropped, total = max(model.unmatchable_probability(b) for b in bursts)
        report(dropped, total, on_unmatchable)
        n_per_round = self.num_detectors / self.num_rounds
        self.window = window or min(self.num_rounds, max(3, 2 * round((n_per_round + 1) ** 0.5)))
        self.commit = commit or max(1, self.window // 2)
        if not 1 <= self.commit <= self.window:
            raise ValueError("commit must be between 1 and window")
        self._args = self._arrays(model, bursts, correlated)
        quiet_only = not self.candidates
        self.threshold = float("inf") if quiet_only or threshold is None else threshold
        self._graph = self._make(core)
        if not quiet_only and threshold is None:
            det = model.sample_quiet(calibration_shots, seed)
            best = self._decode(det)[2]
            self.threshold = alarm_threshold(best, quiet_switch_rate)
            self._graph = self._make(core)
        self.last_choice: np.ndarray | None = None
        self.reset()

    def _order(self, source):
        coords = source.get_detector_coordinates()
        if any(not len(coords.get(d, ())) for d in range(self.num_detectors)):
            raise ValueError("every detector needs coordinates ending in its round (Stim's convention)")
        t = np.array([detector_time(coords[d]) for d in range(self.num_detectors)], float)
        times = np.unique(t)
        self._perm = np.argsort(t, kind="stable")
        rank = np.empty(self.num_detectors, np.int32)
        rank[self._perm] = np.arange(self.num_detectors)
        self._rank = rank
        r = np.searchsorted(times, t[self._perm])
        self._rfirst = np.searchsorted(r, np.arange(len(times) + 1)).astype(np.int32)
        self.num_rounds = len(times)
        #: for each round, the detectors `push` expects events for, in this order
        self.round_detectors = [
            self._perm[a:b] for a, b in zip(self._rfirst[:-1], self._rfirst[1:], strict=True)
        ]

    def _arrays(self, model, bursts, correlated: bool) -> tuple:
        import scipy.sparse as sp

        O = model.edges.O.tocsc()
        ne, nd = model.n_edges, self.num_detectors
        ea, eb, start, inc = edge_arrays(model, self._rank)
        obs = np.zeros(ne, np.uint64)
        for e in range(ne):
            for o in O.indices[O.indptr[e] : O.indptr[e + 1]]:
                obs[e] |= np.uint64(1) << np.uint64(o)

        # edges that share an error mechanism, and that mechanism's probability under each burst
        U2E = model.U2E.tocsr()
        pair: dict[tuple[int, int], list[int]] = {}
        if correlated:
            for u in range(model.n_units):
                es = U2E.indices[U2E.indptr[u] : U2E.indptr[u + 1]]
                for a in es:
                    for b in es:
                        if a != b:
                            pair.setdefault((int(a), int(b)), []).append(u)
        keys = sorted(pair)
        np_ = len(keys)
        first = np.array([k[0] for k in keys], int)
        partner = np.array([k[1] for k in keys], np.int32)
        pstart = np.concatenate([[0], np.cumsum(np.bincount(first, minlength=ne))]).astype(np.int32)
        cols = np.array([u for k in keys for u in pair[k]], int)
        rows = np.array([i for i, k in enumerate(keys) for _ in pair[k]], int)
        P2U = sp.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(np_, model.n_units))

        w = np.empty((len(bursts), ne), np.int32)
        pw = np.empty((len(bursts), np_), np.int32)
        nk = len(bursts) - 1
        llr = np.zeros((nd, nk), np.float32)
        base = np.zeros((self.num_rounds + 1, nk), np.float32)
        q0 = model.detector_probabilities(None)[self._perm]
        rnd = np.repeat(np.arange(self.num_rounds), np.diff(self._rfirst))
        for i, b in enumerate(bursts):
            logs = model.symptom_log(b)
            p = np.clip((1 - np.exp(model.U2E.T @ logs)) / 2, 1e-15, 0.5)
            w[i] = quantised(p)
            joint = (1 - np.exp(P2U @ logs)) / 2
            pw[i] = quantised(np.minimum(0.5, joint / p[first] + p[partner]) if np_ else joint)
            if i:
                q = model.detector_probabilities(b)[self._perm]
                quiet_term = np.log((1 - q) / (1 - q0))
                llr[:, i - 1] = np.log(q / q0) - quiet_term
                per_round = np.bincount(rnd, quiet_term, minlength=self.num_rounds)
                base[1:, i - 1] = np.cumsum(per_round)
        self.num_edges = ne
        return (nd, ne, nk, self.num_rounds, np_, int(correlated)), (
            start,
            inc,
            ea,
            eb,
            obs,
            w,
            pstart,
            partner,
            pw,
            self._rfirst,
            llr,
            base,
        )

    def _make(self, core):
        (nd, ne, nk, nr, np_, corr), arrays = self._args
        return core.make(
            nd, ne, nk, nr, np_, self.window, self.commit, corr, self.threshold, *map(np.ascontiguousarray, arrays)
        )  # fmt: skip

    def _decode(self, shots):
        det = np.ascontiguousarray(np.asarray(shots).astype(bool).astype(np.uint8)[:, self._perm])
        n = len(det)
        flips, choice, best = np.zeros(n, np.uint64), np.zeros(n, np.int32), np.zeros(n, np.float32)
        _core().decode(self._graph, det, flips, choice, best)
        return flips, choice, best

    def _bits(self, flips) -> np.ndarray:
        k = np.arange(self.num_observables, dtype=np.uint64)
        return ((np.asarray(flips, np.uint64)[..., None] >> k) & np.uint64(1)).astype(np.uint8)

    def decode_batch(self, shots) -> np.ndarray:
        """Predicted observable flips, shots x observables, decoding each shot window by window."""
        shots = np.asarray(shots)
        if shots.ndim != 2 or shots.shape[1] != self.num_detectors:
            raise ValueError(f"expected shots x {self.num_detectors} detection events, got {shots.shape}")
        flips, self.last_choice, _ = self._decode(shots)
        self.reset()  # both ways of decoding share one working state
        return self._bits(flips)

    def locate(self, shots) -> list[Candidate | None]:
        """The burst assumed in each shot's last window, or None."""
        self.decode_batch(shots)
        assert self.last_choice is not None
        return [self.candidates[k] if k >= 0 else None for k in self.last_choice]

    # --- live ----------------------------------------------------------------------------------------------

    def reset(self) -> None:
        """Start a new shot."""
        _core().reset(self._graph)
        self.round = 0
        self._flips = 0

    def push(self, events) -> Commit | None:
        """Feed the next round's detection events, ordered as `round_detectors[round]`.

        Returns None while a window is filling, and a `Commit` when this round completes one. The last round
        closes the shot."""
        if self.round >= self.num_rounds:
            raise ValueError("the shot is complete; call reset() to start another")
        ev = np.ascontiguousarray(np.asarray(events).astype(bool)).astype(np.uint8)
        out = _core().push(self._graph, self.round, ev)
        self.round += 1
        if out is None:
            return None
        self._flips ^= out[0]
        return Commit(self._bits(out[0]), self.candidates[out[1]] if out[1] >= 0 else None)

    @property
    def observables(self) -> np.ndarray:
        """Logical flips committed so far in the current shot."""
        return self._bits(self._flips)
