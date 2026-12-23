"""Burst-aware decoding for any Stim circuit: estimate the burst from the syndrome, then match with it.

`BurstAwareDecoder(circuit, template)` is the circuit-agnostic form of the open model's decoder E. It
knows the circuit (with its own noise model) and a burst template, such as a fit from `burst_fit.to_burst`.
It never sees where or when a burst happened.

Construction: candidate bursts on a grid of impact points over the qubits' bounding box (spacing = the
template's length) and onsets every `onset_step` rounds, from `-reach * tau` (a burst that began before the
shot) to the last round. For each candidate it builds the circuit with that burst (`stim_burst.add_burst`),
its detector error model and matcher, and each detector's firing probability; likewise for the quiet
circuit.

Decoding: for each shot, a log-likelihood ratio of every candidate against the quiet model under the
independent-detector approximation, computed as one matrix product per batch. The shot is decoded with the
best candidate's matcher if its score exceeds a threshold, otherwise with the quiet matcher. The threshold
is calibrated on simulated quiet shots so the decoder departs from quiet decoding on at most
`quiet_switch_rate` of burst-free shots.

Information set: ESTIMATED_EVENT (deployable).

`correlated=True` matches with PyMatching's correlated matching (the quiet and every candidate matcher),
the decoder PACER V14 uses; the candidate scores are unchanged.

Two construction methods give the same decoder. `method="reweight"` (default) maps burst locations to
error-model edges once (`burst_reweight.BurstModel`), so each candidate costs a few sparse products, and
each candidate's matcher is built only when a shot first selects it. `method="rebuild"` builds every
candidate's full detector error model, as the first version did; it is kept as the reference the fast
path is tested against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .matchability import matcher_for
from .open_model.decoders import firing_probabilities
from .stim_burst import Burst, add_burst


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    onset: float


def _rounds(circuit) -> int:
    t = [c[-1] for c in circuit.get_detector_coordinates().values() if len(c)]
    return int(max(t) - min(t)) + 1 if t else 1


def candidate_grid(
    source,
    template: Burst,
    spacing: float | None = None,
    onset_step: float | None = None,
    reach: float = 2.0,
) -> list[Candidate]:
    """Candidate impacts for a circuit, or for a `BurstModel` or `DemBurstModel`."""
    if hasattr(source, "positions"):
        xy, R = source.positions(), source.rounds()
    else:
        coords = source.get_final_qubit_coordinates().values()
        xy = np.array([c[:2] if len(c) > 1 else (c[0], 0.0) for c in coords], float)
        R = _rounds(source)
    lo, hi = xy.min(0), xy.max(0)
    s = spacing or template.length
    xs = np.arange(lo[0], hi[0] + s / 2, s) if hi[0] > lo[0] else np.array([lo[0]])
    ys = np.arange(lo[1], hi[1] + s / 2, s) if hi[1] > lo[1] else np.array([lo[1]])
    step = onset_step or max(1.0, template.tau)
    onsets = np.arange(-reach * template.tau, R, step)
    return [Candidate(float(x), float(y), float(t)) for t in onsets for x in xs for y in ys]


class BurstAwareDecoder:
    def __init__(
        self,
        circuit,
        template: Burst,
        candidates: list[Candidate] | None = None,
        threshold: float | None = None,
        quiet_switch_rate: float = 0.02,
        calibration_shots: int = 20000,
        seed: int = 1,
        method: str = "reweight",
        model=None,
        cache_size: int | None = 256,
        correlated: bool = False,
        decoder="matching",
        **grid_kw,
    ):

        self.circuit, self.template, self.method = circuit, template, method
        self.correlated = correlated
        self.engine = decoder
        if decoder != "matching" and method != "reweight":
            raise ValueError("decoders other than matching need method='reweight'")
        if correlated and method != "reweight":
            raise ValueError("correlated matching needs method='reweight'")
        self.candidates = (
            candidates
            if candidates is not None
            else candidate_grid(model if model is not None else circuit, template, **grid_kw)
        )
        from collections import OrderedDict

        # Reweighted matchers are built lazily and kept in a bounded LRU cache (cache_size=None: unbounded).
        # Rebuilt matchers are all made at construction and never evicted.
        self._matchers: OrderedDict[int, object] = OrderedDict()
        self.cache_size = cache_size if method == "reweight" else None
        if self.cache_size is not None and self.cache_size < 1:
            raise ValueError("cache_size must be at least 1, or None")
        W, c0 = [], []
        if method == "reweight":
            from .burst_reweight import BurstModel

            self.model = model or BurstModel(circuit)
            self.quiet = self.model.decoder(None, decoder, correlated=correlated)
            q0 = self.model.detector_probabilities(None)
            for c in self.candidates:
                q = self.model.detector_probabilities(self._burst(c))
                W.append(np.log(q / q0) - np.log((1 - q) / (1 - q0)))
                c0.append(float(np.log((1 - q) / (1 - q0)).sum()))
        elif method == "rebuild":
            quiet = circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
            n = quiet.num_detectors
            q0 = firing_probabilities(quiet, n)
            self.quiet = matcher_for(quiet)
            for i, c in enumerate(self.candidates):
                noisy = add_burst(circuit, self._burst(c))
                dem = noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
                q = firing_probabilities(dem, n)
                W.append(np.log(q / q0) - np.log((1 - q) / (1 - q0)))
                c0.append(float(np.log((1 - q) / (1 - q0)).sum()))
                self._matchers[i] = matcher_for(dem)
        else:
            raise ValueError(f"unknown method {method!r}")
        self.W = np.array(W).T
        self.c0 = np.array(c0)
        if threshold is None:
            det = (
                self.model.sample_quiet(calibration_shots, seed)
                if method == "reweight"
                else circuit.compile_detector_sampler(seed=seed).sample(calibration_shots)
            )
            threshold = float(np.quantile(self.scores(det).max(1), 1.0 - quiet_switch_rate))
        self.threshold = threshold
        self.last_choice: np.ndarray | None = None

    def _burst(self, c: Candidate) -> Burst:
        return replace(self.template, x=c.x, y=c.y, onset=c.onset)

    def matcher(self, k: int):
        """Candidate k's matcher, built on first use (reweight) or at construction (rebuild)."""
        if k in self._matchers:
            self._matchers.move_to_end(k)
            return self._matchers[k]
        m = self.model.decoder(self._burst(self.candidates[k]), self.engine, correlated=self.correlated)
        self._matchers[k] = m
        if self.cache_size is not None:
            while len(self._matchers) > self.cache_size:
                self._matchers.popitem(last=False)
        return m

    @property
    def matchers(self) -> list:
        return [self.matcher(k) for k in range(len(self.candidates))]

    def scores(self, det: np.ndarray) -> np.ndarray:
        return det.astype(np.float64) @ self.W + self.c0

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        s = self.scores(det)
        best = s.argmax(1)
        use = s[np.arange(len(det)), best] > self.threshold
        pred = np.array(self.quiet.decode_batch(det))
        for k in np.unique(best[use]):
            rows = np.nonzero(use & (best == k))[0]
            pred[rows] = self.matcher(int(k)).decode_batch(det[rows])
        self.last_choice = np.where(use, best, -1)
        return pred

    def locate(self, det: np.ndarray) -> list[Candidate | None]:
        s = self.scores(det)
        best = s.argmax(1)
        return [self.candidates[k] if s[i, k] > self.threshold else None for i, k in enumerate(best)]


def compare(
    circuit,
    template: Burst,
    bursts: list[Burst],
    shots: int = 2000,
    seed: int = 0,
    decoder: BurstAwareDecoder | None = None,
) -> dict:
    """Logical failures under quiet decoding (D0), burst-aware decoding (E) and the realised burst (F) for
    each burst, plus E's failures on burst-free shots; and E's share of the D0-to-F gap. All three use the
    decoder's own engine (correlated matching by default)."""

    dec = decoder or BurstAwareDecoder(circuit, template, correlated=True)
    rows = []
    for i, b in enumerate(bursts):
        noisy = add_burst(circuit, b)
        det, obs = noisy.compile_detector_sampler(seed=seed + i).sample(shots, separate_observables=True)
        f = (
            matcher_for(noisy, correlated=dec.correlated)
            if dec.engine == "matching"
            else dec.model.decoder(b, dec.engine)
        )
        rows.append(
            {
                k: float((np.asarray(m.decode_batch(det)) != obs).any(1).mean())
                for k, m in (("D0", dec.quiet), ("E", dec), ("F", f))
            }
        )
    det, obs = circuit.compile_detector_sampler(seed=seed + 10_000).sample(
        shots * 2, separate_observables=True
    )
    quiet = {
        k: float((np.asarray(m.decode_batch(det)) != obs).any(1).mean())
        for k, m in (("D0", dec.quiet), ("E", dec))
    }
    d0, e, f = (float(np.mean([r[k] for r in rows])) for k in ("D0", "E", "F"))
    return {
        "per_burst": rows,
        "mean": {"D0": d0, "E": e, "F": f},
        "quiet": quiet,
        "gap_closed": (d0 - e) / (d0 - f) if d0 > f else math.nan,
        "candidates": len(dec.candidates),
    }
