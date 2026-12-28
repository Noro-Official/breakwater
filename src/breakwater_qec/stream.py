"""Burst-aware decoding that remembers earlier shots.

`BurstAwareDecoder` judges every shot on its own. Many bursts last far longer than a shot (about 470 rounds on
Willow, tens of thousands on Sycamore), so the shots before this one already say that a burst is on, where it is and
how strong. `StreamDecoder` keeps that evidence:

    dec = bw.StreamDecoder(circuit)
    predictions = dec.decode_batch(shots)      # shots in the order they were taken; memory carries over between calls
    dec.reset()                                # after a pause, or before unrelated data

How it decides. Each candidate k is a burst that holds steady for a shot: a place, a size and a strength. Its evidence
after shot t is

    M[t, k] = ((1 - f) M[t-1, k] + f) exp(b[k] s[t, k])

where s is the log-likelihood ratio of shot t's detection events, treated as independent, f is the share of memory
forgotten per shot, and b[k] corrects for detection events that are not independent: it is set on simulated ordinary shots
so that exp(b s) averages one. Then every M[t, k] averages one on ordinary shots, whatever came before, and so does their
mean over k. By Markov's inequality the mean exceeds 1 / `quiet_switch_rate` on at most that share of ordinary shots, as far
as the simulated shots pin down b. In practice it does so far less often, so the alarm is set lower, where simulated
ordinary records reach it at `quiet_switch_rate`. Shots without one are decoded by `BurstAwareDecoder`, which still catches bursts shorter than a shot.

A shot is decoded with evidence up to and including itself. For recorded data, `decode_batch(shots, offline=True)` also
runs the same memory backwards from the shots that followed. The product of the two still averages one on ordinary shots.
"""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from .burst_decode import alarm_threshold
from .stim_burst import Burst, for_search

STRENGTHS = (0.01, 0.02, 0.04, 0.08)
SIZES = (1.5, 4.0)  # footprint lengths, in units of the spacing between neighbouring qubits
# What a burst does, as shares of its strength: depolarising errors, phase errors, readout flips.
KINDS = ((1.0, 0.6, 1.0), (0.0, 1.0, 0.0))
STEADY = 1e9  # rounds: a burst that does not fade within a shot
CAP = 1e6  # evidence is held to this, so that a burst that has ended is dropped within a few shots


def tilt(scores: np.ndarray) -> np.ndarray:
    """The largest b in (0, 1] for each column with mean(exp(b * scores)) <= 1."""
    s = np.asarray(scores, float)
    lo, hi = np.zeros(s.shape[1]), np.ones(s.shape[1])

    def fine(b):
        x = s * b
        top = x.max(0)
        return top + np.log(np.exp(x - top).mean(0)) <= 0

    ok = fine(hi)
    lo[ok] = 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        good = fine(mid)
        lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
    return lo


class StreamDecoder:
    """A burst-aware decoder for shots taken one after another. See the module's docstring."""

    def __init__(
        self,
        circuit,
        *,
        sizes=SIZES,
        strengths=STRENGTHS,
        kinds=KINDS,
        spacing: float = 1.0,
        memory: float = 20.0,
        quiet_switch_rate: float = 1e-4,
        calibration_shots: int = 50_000,
        seed: int = 1,
        single_shot=None,
        evidence: str = "errors",
        **options,
    ):
        from .burst_decode import candidate_grid
        from .drop_in import BurstAwareDecoder, load, neighbour_spacing
        from .evidence import Evidence

        circuit = load(circuit)
        self.single = single_shot or BurstAwareDecoder(
            circuit, quiet_switch_rate=quiet_switch_rate, seed=seed, **options
        )
        self.model = self.single.decoder.model
        self._engine, self._correlated = self.single.decoder.engine, self.single.decoder.correlated
        if self._engine != "matching":
            evidence = "events"  # the errors are found by matching, which such a code may not allow
        self.circuit = circuit
        unit = neighbour_spacing(circuit)
        self.bursts: list[Burst] = []
        for size in sizes:
            t = for_search(Burst(x=0, y=0, length=size * unit, tau=STEADY))
            places = sorted({(c.x, c.y) for c in candidate_grid(self.model, t, spacing=spacing * t.length)})
            for relax, phase, meas in kinds:
                for p in strengths:
                    for x, y in places:
                        b = replace(t, x=x, y=y, p_depol=relax * p, p_phase=phase * p, p_meas=meas * p)
                        self.bursts.append(b)
        try:
            from . import _core
        except ImportError:  # no compiled core: the same steps in NumPy, slower
            _core = None  # type: ignore[assignment]
        self._core = _core
        self.evidence = Evidence.build(self.model, len(self.bursts)) if evidence == "errors" else None
        q0 = self.model.detector_probabilities(None)
        W, c0 = [], []
        for k, b in enumerate(self.bursts):
            logs = self.model.symptom_log(b)
            if self.evidence is not None:
                self.evidence.add(k, self.model.edges_from(logs))
            q = self.model.detectors_from(logs)
            W.append(np.log(q / q0) - np.log((1 - q) / (1 - q0)))
            c0.append(np.log((1 - q) / (1 - q0)).sum())
        self._w, self._c = np.asarray(W, np.float32).T, np.asarray(c0, np.float32)
        self.forget = 1.0 / memory
        self.quiet_switch_rate = quiet_switch_rate
        self._matchers: OrderedDict[int, object] = OrderedDict()
        self.calibrated = self._warned = False  # calibrated: on the device's own shots
        self._seen = self._on = 0
        self._set_levels(
            np.asarray(self.model.sample_quiet(calibration_shots, seed + 17)),
            np.asarray(self.model.sample_quiet(2 * calibration_shots, seed + 18)),
        )

    def calibrate(self, ordinary: np.ndarray, seed: int = 0) -> StreamDecoder:
        """Learn what ordinary shots look like from the device itself, and return self.

        A device is never exactly as noisy as its circuit model says. Left alone, a steady excess of errors looks like a
        burst that never ends. Give `ordinary` detection events (shots x detectors) in the order they were taken, at
        least 20,000 and without bursts. No logical outcomes are needed. Half of them set how much each candidate's
        evidence counts, the other half set the alarm."""
        x = np.asarray(ordinary)
        if x.ndim != 2 or x.shape[1] != self.model.num_detectors:
            raise ValueError(f"expected shots x {self.model.num_detectors} detection events, got {x.shape}")
        if len(x) < 20_000:
            raise ValueError(f"calibration needs at least 20,000 ordinary shots, got {len(x):,}")
        half, self.calibrated = len(x) // 2, True
        self._set_levels(x[:half], x[half:])

        def sample(shots: int, seed: int) -> np.ndarray:
            return x[np.random.default_rng(seed).integers(0, len(x), shots)]

        search = self.single.decoder
        search.calibrate(sample, self.quiet_switch_rate, shots=min(20_000, len(x)), seed=seed)
        return self

    def _set_levels(self, first: np.ndarray, second: np.ndarray, records: int = 100) -> None:
        """`tilt` from the first shots. From the second, the alarm: lowered from its bound to the level that ordinary
        records reach at `quiet_switch_rate`."""
        self.tilt = np.ones(len(self.bursts), np.float32)
        self.tilt = tilt(self.scores(first)).astype(np.float32)
        length = len(second) // records
        x = second[: records * length].reshape(records, length, -1)
        self.alarm = {}
        for offline in (False, True):
            self.reset()
            self.alarm[offline] = 1.0 / self.quiet_switch_rate
            self.choose(x, offline)
            level = alarm_threshold(np.log(self.last_evidence).ravel(), self.quiet_switch_rate)
            self.alarm[offline] = min(1.0 / self.quiet_switch_rate, max(1.0, math.exp(level)))
        self.reset()
        self._seen = self._on = 0

    def scores(self, det: np.ndarray) -> np.ndarray:
        """Tilted log-likelihood ratio of every candidate, for each shot."""
        det = np.asarray(det)
        out = np.empty((len(det), len(self.bursts)), np.float32)
        for i in range(0, len(det), 8192):
            x = det[i : i + 8192]
            out[i : i + 8192] = (
                self.evidence.every(x)
                if self.evidence is not None
                else x.astype(np.float32) @ self._w + self._c
            )
        return out * self.tilt

    def reset(self) -> None:
        """Forget the shots seen so far."""
        self._m: np.ndarray | None = None
        self.last_choice: np.ndarray = np.zeros(0, int)
        self.last_evidence: np.ndarray = np.zeros(0)

    def _carry(self, x, m, later, backward: bool = False):
        """Take one record's scores (shots x candidates) into its memory `m`, in place.

        Forward: each shot's best candidate and mean evidence, times `later` if that is not empty. Backward: fills the
        first rows of `later` with the evidence of the shots after each one."""
        n = len(x)
        arg, value = np.zeros(n, np.int32), np.zeros(n, np.float32)
        if self._core is not None:
            self._core.remember(x, m, later, arg, value, self.forget, CAP, backward)
            return arg, value
        keep = 1.0 - self.forget
        for t in range(n - 1, -1, -1) if backward else range(n):
            if backward and t < len(later):
                later[t] = m * keep + self.forget
            # Scaled together, never clipped one by one: the best candidate must stay the best.
            m[:] = (m * keep + self.forget) * np.exp(x[t] - max(0.0, float(x[t].max()) - 40.0))
            m *= min(1.0, CAP / float(m.max()))
            if not backward:
                both = m * later[t] if len(later) else m
                arg[t], value[t] = both.argmax(), both.mean(dtype=float)
        return arg, value

    def choose(self, det: np.ndarray, offline: bool = False) -> np.ndarray:
        """The candidate each shot is decoded with, or -1. `det` is shots x detectors, or records x shots x detectors
        for independent records decoded side by side."""
        det = np.asarray(det)
        x = det[None] if det.ndim == 2 else det
        n, T, nd = x.shape
        K = len(self.bursts)
        choice, value = np.empty((n, T), int), np.empty((n, T))
        if self._m is None or len(self._m) != n:
            self._m = np.ones((n, K), np.float32)
        block = max(1, 1024 // n)
        margin = math.ceil(6 / self.forget) if offline else 0
        if offline:
            block = max(block, 4 * margin)  # each block also scores the margin after it
        for lo in range(0, T, block):
            hi = min(T, lo + block)
            end = min(T, hi + margin)
            s = self.scores(x[:, lo:end].reshape(-1, nd)).reshape(n, end - lo, K)
            for i in range(n):
                later = np.empty((hi - lo if offline else 0, K), np.float32)
                if offline:
                    self._carry(s[i], np.ones(K, np.float32), later, backward=True)
                choice[i, lo:hi], value[i, lo:hi] = self._carry(s[i, : hi - lo], self._m[i], later)
        choice[value <= self.alarm[offline]] = -1
        self.last_choice, self.last_evidence = (choice[0], value[0]) if det.ndim == 2 else (choice, value)
        self._warn_if_always_on(choice)
        return self.last_choice

    def _warn_if_always_on(self, choice: np.ndarray) -> None:
        """Bursts are rare. A decoder that sees one in most shots is usually reading ordinary noise as a burst."""
        self._seen += choice.size
        self._on += int((choice >= 0).sum())
        if not self.calibrated and not self._warned and self._seen >= 2000 and self._on > self._seen / 2:
            self._warned = True
            warnings.warn(
                f"StreamDecoder sees a burst in {self._on} of {self._seen} shots. The device is probably noisier than its "
                "model: call calibrate(ordinary_shots) with shots that hold no burst",
                RuntimeWarning,
                stacklevel=4,
            )

    def locate_last(self) -> Burst | None:
        """The burst assumed for the last shot seen, or None. Its place, size, strength and kind are the nearest candidate's."""
        if not self.last_choice.size or self.last_choice.ndim != 1:
            return None
        k = int(self.last_choice[-1])
        return self.bursts[k] if k >= 0 else None

    def matcher(self, k: int):
        """Candidate k's matcher, built on first use. As many are kept as `BurstAwareDecoder` would keep."""
        if k in self._matchers:
            self._matchers.move_to_end(k)
        else:
            self._matchers[k] = self.model.decoder(self.bursts[k], self._engine, correlated=self._correlated)
            while len(self._matchers) > (self.single.decoder.cache_size or math.inf):
                self._matchers.popitem(last=False)
        return self._matchers[k]

    def decode_batch(self, shots: np.ndarray, *, offline: bool = False) -> np.ndarray:
        """Predicted observable flips, shots in the order they were taken.

        offline=True also uses the shots that came after each one, for data that is already recorded."""
        det = np.asarray(shots)
        det = det if det.dtype == np.uint8 else det.astype(np.uint8)
        choice = self.choose(det, offline).reshape(-1)
        x = det.reshape(len(choice), -1)
        rows = np.nonzero(choice < 0)[0]
        if len(rows) > 0.95 * len(
            x
        ):  # copying nearly every shot costs more than decoding a few of them twice
            out = np.array(self.single.decode_batch(x), np.uint8).reshape(len(x), -1)
        else:
            out = np.zeros((len(x), self.model.num_observables), np.uint8)
            if len(rows):
                out[rows] = self.single.decode_batch(x[rows])
        for k in np.unique(choice[choice >= 0]):
            rows = np.nonzero(choice == k)[0]
            out[rows] = np.asarray(self.matcher(int(k)).decode_batch(x[rows])).reshape(len(rows), -1)
        return out.reshape(*det.shape[:-1], -1)
