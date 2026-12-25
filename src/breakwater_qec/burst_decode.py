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
import warnings
from dataclasses import dataclass, replace

import numpy as np

from .evidence import Evidence
from .matchability import matcher_for
from .open_model.decoders import firing_probabilities
from .recheck import DEFAULT_GAP, GapMatcher
from .stim_burst import Burst, add_burst


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    onset: float
    kind: int = 0  # which template, when the decoder searches over several


def _rounds(circuit) -> int:
    t = [c[-1] for c in circuit.get_detector_coordinates().values() if len(c)]
    return int(max(t) - min(t)) + 1 if t else 1


CONFIRM_SHOTS = 100_000  # burst-free shots that calibrate the evidence threshold
SCREEN_RATE = 0.02  # share of burst-free shots that the quick screen passes on to `evidence`


# With no kind of burst named, impact points are this many template lengths apart. Closer ones double the work for
# 1 to 2% fewer failures.
DEFAULT_SPACING = 1.5
CACHE_MB = 1000.0  # memory for reweighted matchers, by default


def alarm_threshold(best, rate: float, bound: float = math.inf) -> float:
    """The score that a share `rate` of burst-free shots exceeds, from their best scores.

    Rates too small to read off the sample are extrapolated: the largest 0.5% of scores are fitted with an
    exponential tail. A score of -inf marks a shot that a screen already rejected. If too few passed to fit
    (little noise), the result is `bound`."""
    best = np.sort(np.asarray(best, float))
    n = len(best)
    if not 0 < rate < 1:
        raise ValueError(f"quiet_switch_rate must be between 0 and 1, got {rate}")
    if rate * n >= 50 or n < 2000:
        # interpolating between two -inf would give NaN
        return float(np.quantile(best, 1.0 - rate, method="linear" if np.isfinite(best).all() else "higher"))
    k = max(20, int(0.005 * n))
    if not np.isfinite(best[-k - 1]):
        return bound
    base = best[-k - 1]
    return float(base + (best[-k:] - base).mean() * math.log(k / n / rate))


def default_templates(model) -> list[Burst]:
    """The bursts searched for when the user names none: small, large and short, large and long, scaled to the code.

    Sizes are in units of the spacing between neighbouring positions of `model` (a `BurstModel` or
    `DemBurstModel`), and times in units of the shot's length. docs/QUICKSTART.md has measured results."""
    from scipy.spatial import cKDTree

    xy = np.unique(model.positions(), axis=0)
    near = cKDTree(xy).query(xy, k=2)[0][:, 1] if len(xy) > 1 else np.ones(1)
    unit, rounds = float(np.median(near)), model.rounds()
    short, long = max(2.0, rounds / 4), 3.0 * rounds
    # A small, short burst is left out: it doubled the candidates, and helped only bursts under one spacing, by 1.5%.
    return [
        Burst(x=0, y=0, length=size * unit, tau=tau, p_depol=0.05, p_phase=0.03, p_meas=0.05)
        for size, tau in ((1.5, long), (4.0, short), (4.0, long))
    ]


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


def default_candidates(model, templates: list[Burst]) -> list[Candidate]:
    """The search grid for `default_templates`."""
    return [
        replace(c, kind=i)
        for i, t in enumerate(templates)
        for c in candidate_grid(model, t, spacing=DEFAULT_SPACING * t.length)
    ]


class BurstAwareDecoder:
    def __init__(
        self,
        circuit,
        template: Burst | list[Burst],
        candidates: list[Candidate] | None = None,
        threshold: float | None = None,
        quiet_switch_rate: float = 0.02,
        calibration_shots: int = 20000,
        seed: int = 1,
        method: str = "reweight",
        model=None,
        cache_size: int | str | None = "auto",
        correlated: bool = False,
        decoder="matching",
        confirm: bool = False,
        recheck=None,
        recheck_gap: float = DEFAULT_GAP,
        burst_lasts: float | None = None,
        **grid_kw,
    ):

        self.templates = [template] if isinstance(template, Burst) else list(template)
        self.circuit, self.template, self.method = circuit, self.templates[0], method
        self.correlated = correlated
        self.engine = decoder
        if decoder != "matching" and method != "reweight":
            raise ValueError("decoders other than matching need method='reweight'")
        if correlated and method != "reweight":
            raise ValueError("correlated matching needs method='reweight'")
        if recheck is not None and (decoder != "matching" or method != "reweight"):
            raise ValueError(
                "recheck= needs the matching decoder: it re-decodes the shots matching is unsure of"
            )
        if burst_lasts is not None and not burst_lasts >= 1:
            raise ValueError(f"burst_lasts is a number of shots, at least 1, got {burst_lasts}")
        self.recheck, self.recheck_gap, self.burst_lasts = recheck, recheck_gap, burst_lasts
        self.quiet_switch_rate = quiet_switch_rate
        self.candidates = (
            candidates
            if candidates is not None
            else [
                replace(c, kind=i)
                for i, t in enumerate(self.templates)
                for c in candidate_grid(model if model is not None else circuit, t, **grid_kw)
            ]
        )
        from collections import OrderedDict

        # Reweighted matchers are built lazily and kept in a bounded LRU cache (cache_size=None: unbounded).
        # Rebuilt matchers are all made at construction and never evicted.
        self._matchers: OrderedDict[int, object] = OrderedDict()
        # "auto" keeps as many as fit in about CACHE_MB. A matcher that has decoded shots holds about five times
        # what it held when built: 2.5 MB at d = 5, 19 MB at d = 9, 36 MB at d = 11.
        self.cache_size: int | None = None
        if method == "reweight" and cache_size == "auto":
            units = (model.n_units if model is not None else 0) or 5000
            self.cache_size = int(min(1024, max(4, CACHE_MB / (4.5e-4 * units))))
        elif method == "reweight":
            assert cache_size is None or isinstance(cache_size, int)
            self.cache_size = cache_size
        if self.cache_size is not None and self.cache_size < 1:
            raise ValueError("cache_size must be at least 1, or None")
        # With `recheck`, each burst model also needs a gap matcher and sometimes a slow decoder.
        self._gap_matchers: OrderedDict[int, object] = OrderedDict()
        self._second: OrderedDict[int, object] = OrderedDict()
        if recheck is not None and self.cache_size is not None:
            self.cache_size = max(1, self.cache_size // 3)
        W, c0 = [], []
        table: Evidence | None = None
        if method == "reweight":
            from .burst_reweight import BurstModel

            self.model = model or BurstModel(circuit)
            self.quiet = self.model.decoder(None, decoder, correlated=correlated)
            q0 = self.model.detector_probabilities(None)
            if confirm and threshold is None and decoder == "matching" and self.candidates:
                table = Evidence.build(self.model, len(self.candidates))
                if table is None:
                    warnings.warn(
                        "Breakwater's compiled core is missing, so bursts are found less often and decoding is slower. "
                        "Install a published wheel (pip install breakwater-qec), or install a C compiler and "
                        "reinstall from source.",
                        RuntimeWarning,
                        stacklevel=3,
                    )
            for k, c in enumerate(self.candidates):
                logs = self.model.symptom_log(self._burst(c))
                if table is not None:
                    table.add(k, self.model.edges_from(logs))
                q = self.model.detectors_from(logs)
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
        self.quiet_observables = circuit.num_observables if model is None else model.num_observables
        self.W = np.array(W).T
        self.c0 = np.array(c0)
        self._llr = np.ascontiguousarray(self.W, np.float32)
        self._base = np.ascontiguousarray(self.c0, np.float32)
        # With `confirm`, `threshold` is a loose screen and `evidence` decides. It needs the compiled core.
        self.evidence: Evidence | None = table
        self.evidence_threshold = -math.inf
        self.threshold = threshold if threshold is not None else math.inf
        if threshold is None:

            def quiet(shots: int, seed: int) -> np.ndarray:
                if method == "reweight":
                    return self.model.sample_quiet(shots, seed)
                return circuit.compile_detector_sampler(seed=seed).sample(shots)

            self.calibrate(quiet, quiet_switch_rate, calibration_shots, seed)
        self.last_choice: np.ndarray | None = None
        self.last_rechecked: np.ndarray | None = None
        if burst_lasts is not None and self.evidence is None:
            raise ValueError(
                "burst_lasts= needs matching, the default threshold and Breakwater's compiled core (a published wheel)"
            )

    def calibrate(self, sample, rate: float, shots: int = 20_000, seed: int = 1) -> None:
        """Set the thresholds so that a share `rate` of burst-free shots uses a burst model.

        `sample(shots, seed)` returns burst-free detection events; `trial` passes shots at the device's own
        noise level."""
        # The screen must let through more than is asked for, or `evidence` would have nothing to decide.
        screen = rate if self.evidence is None else min(0.5, max(SCREEN_RATE, 3 * rate))
        self.threshold = alarm_threshold(self.best(sample(shots, seed))[1], screen)
        if self.evidence is not None:
            more = sample(max(shots, CONFIRM_SHOTS), seed + 1)
            # Under quiet noise a likelihood ratio exceeds e^t at most a share e^-t of the time, so this bound
            # keeps the rate for the best of all candidates without needing samples.
            bound = math.log(len(self.candidates) / rate)
            self.evidence_threshold = max(0.0, alarm_threshold(self.weigh(more)[1], rate, bound))

    def _burst(self, c: Candidate) -> Burst:
        return replace(self.templates[c.kind], x=c.x, y=c.y, onset=c.onset)

    def matcher(self, k: int):
        """Candidate k's matcher, built on first use (reweight) or at construction (rebuild)."""
        return self._kept(
            self._matchers,
            k,
            lambda: self.model.decoder(
                self._burst(self.candidates[k]), self.engine, correlated=self.correlated
            ),
        )

    def _kept(self, cache, k: int, make):
        """`cache[k]`, made if missing; the least recently used entries go once there are `cache_size`."""
        if k in cache:
            cache.move_to_end(k)
            return cache[k]
        cache[k] = made = make()
        while self.cache_size is not None and len(cache) > self.cache_size:
            cache.popitem(last=False)
        return made

    @property
    def matchers(self) -> list:
        return [self.matcher(k) for k in range(len(self.candidates))]

    def scores(self, det: np.ndarray) -> np.ndarray:
        return det.astype(np.float64) @ self.W + self.c0

    def best(self, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each shot's best candidate and its score, worked out in blocks to keep memory small."""
        try:
            from ._core import score
        except ImportError:  # no compiled core: the same sums in NumPy
            score = None
        if score is not None and len(self.candidates):
            x = np.ascontiguousarray(np.asarray(det).astype(bool)).view(np.uint8)
            a, t = np.zeros(len(x), np.int32), np.zeros(len(x), np.float32)
            score(x, self._llr, self._base, a, t)
            return a.astype(int), t.astype(float)
        arg, top = np.zeros(len(det), int), np.zeros(len(det))
        for i in range(0, len(det), 4096):
            s = self.scores(det[i : i + 4096])
            arg[i : i + 4096] = s.argmax(1)
            top[i : i + 4096] = s.max(1)
        return arg, top

    def weigh(self, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each shot's best candidate and the evidence for it (-inf for shots that fail the quick screen)."""
        det = np.asarray(det).astype(np.uint8)
        arg, top = self.best(det)
        if self.evidence is None:
            return arg, top
        value = np.full(len(det), -np.inf)
        rows = np.nonzero(top > self.threshold)[0]
        if len(rows):
            arg[rows], value[rows] = self.evidence(det[rows])
        return arg, value

    def choose(self, det: np.ndarray) -> np.ndarray:
        """The candidate each shot is decoded with, or -1 for the quiet model."""
        if self.burst_lasts is not None:
            return self._choose_in_order(np.asarray(det).astype(np.uint8))
        arg, value = self.weigh(det)
        return np.where(
            value > (self.threshold if self.evidence is None else self.evidence_threshold), arg, -1
        )

    def _choose_in_order(self, det: np.ndarray) -> np.ndarray:
        """`choose` for consecutive shots: evidence in one shot makes a burst likelier in the next.

        A two-state chain: a burst starts at a rate that puts a share `quiet_switch_rate` of shots inside one, and
        ends in each shot with probability 1/burst_lasts. Only this shot and earlier ones count."""
        assert self.evidence is not None and self.burst_lasts is not None
        arg, value = self.evidence(det)
        gain = value - math.log(max(1, len(self.candidates)))  # the burst's place is as unknown as before
        end = 1.0 / self.burst_lasts
        start = self.quiet_switch_rate * end
        p, on = self.quiet_switch_rate, np.zeros(len(det), bool)
        for i, g in enumerate(gain.tolist()):
            odds = math.log(p / (1 - p)) + g
            on[i] = odds > 0
            q = 1 / (1 + math.exp(-min(max(odds, -700.0), 700.0)))
            p = q * (1 - end) + (1 - q) * start
            p = min(max(p, 1e-300), 1 - 1e-12)
        return np.where(on, arg, -1)

    def _second_opinion(self, k: int, det: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """Decode again, in place, the shots whose answer in `pred` matching is unsure of. Returns which."""
        burst = None if k < 0 else self._burst(self.candidates[k])
        matcher = self._kept(
            self._gap_matchers,
            k,
            lambda: GapMatcher(self.model.detector_error_model(burst)),
        )
        unsure = matcher.gaps(det, pred) < self.recheck_gap
        if unsure.any():
            slow = self._kept(self._second, k, lambda: self.model.decoder(burst, self.recheck))
            pred[unsure] = np.asarray(slow.decode_batch(det[unsure])).reshape(int(unsure.sum()), -1)
        return unsure

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        choice = self.choose(det)
        again = np.zeros(len(det), bool)
        pred = np.zeros((len(det), self.quiet_observables), np.uint8)
        # Matchers already in the cache go first: in plain order, a batch that needs more than fit would evict
        # each one just before its turn.
        for k in sorted(np.unique(choice).tolist(), key=lambda k: k not in self._matchers):
            rows = np.nonzero(choice == k)[0]
            m = self.quiet if k < 0 else self.matcher(int(k))
            got = np.array(m.decode_batch(det[rows]), np.uint8).reshape(len(rows), -1)
            if self.recheck is not None:
                again[rows] = self._second_opinion(int(k), np.asarray(det)[rows], got)
            pred[rows] = got
        self.last_choice, self.last_rechecked = choice, again
        return pred

    def locate(self, det: np.ndarray) -> list[Candidate | None]:
        return [self.candidates[k] if k >= 0 else None for k in self.choose(det)]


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
