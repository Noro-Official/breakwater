"""Burst-aware matching on Fusion Blossom: one solver per circuit, new edge weights with every syndrome.

PyMatching fixes a graph's weights when the matcher is built, so burst-aware decoding with PyMatching builds a
new `pymatching.Matching` for every burst it reweights for (`burst_reweight.BurstModel.matching`), and
`burst_decode.BurstAwareDecoder` keeps the ones it has built in a cache. Fusion Blossom (Wu and Zhong,
arXiv:2305.08307) takes weights as part of each syndrome (`SyndromePattern(dynamic_weights=...)`): the
solver is built once from the burst-free graph, a shot's defects arrive with the weights of the edges a burst
changed, and `clear()` puts the burst-free weights back for the next shot. No graph is rebuilt.

This module uses that interface for both kinds of burst-aware decoding in Breakwater:

- `FusionBurstMatching`: a trigger said where and when a burst hit. `decode_batch(det, burst)` matches with
  the burst's weights, the same graph `drop_in.burst_matching` gives PyMatching.
- `FusionBurstAware`: no trigger. Candidate bursts are scored exactly as in
  `burst_decode.BurstAwareDecoder` (same candidates, scores and threshold); a shot that clears the threshold
  is solved with its best candidate's weights instead of with a rebuilt PyMatching matcher.

The graph. Fusion Blossom wants one edge per pair of vertices and integer weights. `BurstModel`'s edges are
grouped by detector pair (each boundary edge ends on a virtual vertex of its own, which matches the same
way as PyMatching's `use_virtual_boundary_node=True`). Where several edges join the same pair, the lightest
one is used and its observables are the ones reported, which is PyMatching's default
`merge_strategy="smallest-weight"`. Since a
burst can change which parallel edge is lightest, the choice is made per burst. Weights log((1 - p) / p)
are multiplied by `resolution` and rounded to even integers (Fusion Blossom's dual variables move in half
steps of a weight). PyMatching also rounds weights to integers internally, so the two can break near-ties
differently; both return a minimum-weight matching of their own integer graph.

Only edges whose integer weight differs from the burst-free one are sent with a shot, so the cost of a
burst grows with its footprint, not with the size of the graph.

Needs `pip install fusion-blossom` (tested with 0.2.13).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from .burst_reweight import BurstModel
from .stim_burst import Burst

DEFAULT_RESOLUTION = 1000.0


@dataclass
class Weights:
    """One burst's weights in the Fusion Blossom graph: the edges that differ from burst-free decoding, and
    which parallel edge stands for each pair (so the right observables are reported)."""

    dynamic: list[tuple[int, int]]  # (pair index, even integer weight) for pairs whose weight changed
    chosen: np.ndarray  # edge column of BurstModel.edges standing for each pair


class FusionBurstMatching:
    """Exact minimum-weight matching on Fusion Blossom with a known burst's weights loaded per shot.

    model: the circuit's `BurstModel` (`drop_in.burst_model(circuit)` caches one).
    resolution: integer weight units per unit of log((1 - p) / p).
    """

    def __init__(self, model: BurstModel, resolution: float = DEFAULT_RESOLUTION):
        import fusion_blossom as fb
        import scipy.sparse as sp

        self.model, self.resolution = model, float(resolution)
        H = sp.csc_matrix(model.edges.H)
        O = sp.csc_matrix(model.edges.O)
        n_det = model.num_detectors
        self.num_detectors, self.num_observables = n_det, model.num_observables
        self.boundary = n_det
        n_col = H.shape[1]
        pair_of: dict[tuple[int, int], int] = {}
        col_pair = np.empty(n_col, np.int64)
        for j in range(n_col):
            dets = H.indices[H.indptr[j] : H.indptr[j + 1]]
            a, b = (int(dets[0]), self.boundary) if len(dets) == 1 else sorted((int(dets[0]), int(dets[1])))
            col_pair[j] = pair_of.setdefault((a, b), len(pair_of))
        self.pairs = list(pair_of)
        self.n_pairs = len(self.pairs)
        self.col_pair = col_pair
        self._one_per_pair = self.n_pairs == n_col  # no parallel edges: pair weights are column weights
        if self._one_per_pair:
            self._col_of_pair = np.empty(n_col, np.int64)
            self._col_of_pair[col_pair] = np.arange(n_col)
        # columns sorted by pair, so per-pair minima are one reduceat
        self._order = np.argsort(col_pair, kind="stable")
        self._starts = np.flatnonzero(np.r_[True, np.diff(col_pair[self._order]) != 0])
        col_obs = np.zeros((n_col, max(1, self.num_observables)), np.uint8)
        for j in range(n_col):
            col_obs[j, O.indices[O.indptr[j] : O.indptr[j + 1]]] = 1
        self.col_obs = col_obs[:, : self.num_observables]
        quiet_w, self.quiet_chosen = self._pair_weights(model.edge_probabilities(None))
        self.quiet_w = quiet_w
        # each boundary edge gets its own virtual vertex: same matchings as one shared boundary vertex
        # (a virtual vertex may be matched any number of times), and about 1.4x faster in Fusion Blossom
        # 0.2.13 than one vertex of high degree
        fb_edges: list[tuple[int, int, int]] = []
        virtual: list[int] = []
        for (a, b), w in zip(self.pairs, quiet_w):
            if b == self.boundary:
                b = n_det + len(virtual)
                virtual.append(b)
            fb_edges.append((a, b, int(w)))
        init = fb.SolverInitializer(n_det + len(virtual), fb_edges, virtual)
        self._fb = fb
        self.solver = fb.SolverSerial(init)
        self._quiet = Weights([], self.quiet_chosen)

    def _pair_weights(self, p_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = np.log((1 - p_edges) / p_edges)
        if self._one_per_pair:
            pw = w[self._col_of_pair]
            return 2 * np.rint(np.maximum(pw, 0.0) * self.resolution / 2).astype(np.int64), self._col_of_pair
        ws = w[self._order]
        pair_min = np.minimum.reduceat(ws, self._starts)
        # first column of each pair attaining the minimum
        pair_sorted = self.col_pair[self._order]
        is_min = ws <= pair_min[pair_sorted]
        first = np.full(self.n_pairs, -1, np.int64)
        idx = np.flatnonzero(is_min)
        _, keep = np.unique(pair_sorted[idx], return_index=True)
        first[pair_sorted[idx[keep]]] = self._order[idx[keep]]
        iw = 2 * np.rint(np.maximum(pair_min, 0.0) * self.resolution / 2).astype(np.int64)
        return iw, first

    def weights(self, burst: Burst | None) -> Weights:
        """The burst's dynamic weights (burst-free if None)."""
        if burst is None:
            return self._quiet
        iw, chosen = self._pair_weights(self.model.edge_probabilities(burst))
        idx = np.flatnonzero(iw != self.quiet_w)
        return Weights(list(zip(idx.tolist(), iw[idx].tolist())), chosen)

    def float_weights(self, burst: Burst | None) -> np.ndarray:
        """log((1 - p) / p) of every edge column, before rounding (for checking matchings)."""
        p = self.model.edge_probabilities(burst)
        return np.log((1 - p) / p)

    def solve_edges(self, defects, weights: Weights) -> np.ndarray:
        """Edge columns of BurstModel.edges in a minimum-weight correction for these defects."""
        if len(defects) == 0:
            return np.zeros(0, np.int64)
        self.solver.solve(
            self._fb.SyndromePattern(
                defect_vertices=[int(d) for d in defects], dynamic_weights=weights.dynamic
            )
        )
        sub = self.solver.subgraph()
        self.solver.clear()  # restores burst-free weights
        return weights.chosen[np.asarray(sub, np.int64)]

    def decode_with(self, det: np.ndarray, weights: Weights) -> np.ndarray:
        det = np.atleast_2d(np.asarray(det))
        out = np.zeros((len(det), self.num_observables), np.uint8)
        for i, row in enumerate(det):
            cols = self.solve_edges(np.flatnonzero(row), weights)
            if len(cols):
                out[i] = np.bitwise_xor.reduce(self.col_obs[cols], axis=0)
        return out

    def decode_batch(self, det: np.ndarray, burst: Burst | None = None) -> np.ndarray:
        """Predicted observable flips, as `pymatching.Matching.decode_batch` returns them."""
        return self.decode_with(det, self.weights(burst))

    def decode(self, syndrome, burst: Burst | None = None) -> np.ndarray:
        return self.decode_batch(np.asarray(syndrome, np.uint8).reshape(1, -1), burst)[0]


class FusionBurstAware:
    """`burst_decode.BurstAwareDecoder` (decoder E) with Fusion Blossom doing the matching.

    Candidates, scores and the switching threshold are taken from `decoder` (a
    `BurstAwareDecoder(circuit, template, method="reweight")`, or `drop_in.BurstAwareMatching(...).decoder`),
    so both backends choose the same burst for every shot; only the matching differs. Each candidate's dynamic
    weights are computed the first time a shot selects it and kept in a bounded LRU cache, as the PyMatching
    path keeps its matchers.
    """

    def __init__(self, decoder, resolution: float = DEFAULT_RESOLUTION, cache_size: int | None = 256):
        if getattr(decoder, "method", "reweight") != "reweight":
            raise ValueError("FusionBurstAware needs a BurstAwareDecoder built with method='reweight'")
        self.decoder = decoder
        self.fusion = FusionBurstMatching(decoder.model, resolution)
        self.cache_size = cache_size
        self._weights: OrderedDict[int, Weights] = OrderedDict()
        self.num_detectors, self.num_observables = self.fusion.num_detectors, self.fusion.num_observables
        self.last_choice: np.ndarray | None = None

    def candidate_weights(self, k: int) -> Weights:
        if k in self._weights:
            self._weights.move_to_end(k)
            return self._weights[k]
        c = self.decoder.candidates[k]
        w = self.fusion.weights(replace(self.decoder.template, x=c.x, y=c.y, onset=c.onset))
        self._weights[k] = w
        if self.cache_size is not None:
            while len(self._weights) > self.cache_size:
                self._weights.popitem(last=False)
        return w

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        det = np.atleast_2d(np.asarray(det, np.uint8))
        s = self.decoder.scores(det)
        best = s.argmax(1)
        use = s[np.arange(len(det)), best] > self.decoder.threshold
        out = np.zeros((len(det), self.num_observables), np.uint8)
        quiet = self.fusion.weights(None)
        for i, row in enumerate(det):
            w = self.candidate_weights(int(best[i])) if use[i] else quiet
            cols = self.fusion.solve_edges(np.flatnonzero(row), w)
            if len(cols):
                out[i] = np.bitwise_xor.reduce(self.fusion.col_obs[cols], axis=0)
        self.last_choice = np.where(use, best, -1)
        return out

    def decode(self, syndrome) -> np.ndarray:
        return self.decode_batch(np.asarray(syndrome, np.uint8).reshape(1, -1))[0]
