"""Fit a burst model to QEC syndrome data: find bursts in detection events, measure each, summarise.

Input: a Stim circuit (for detector coordinates and types) and its detection events in acquisition order,
streamed in chunks of shots. Shots are treated as consecutive in time, as in experiments that record
shots back to back (Google's 2024 repetition-code data show bursts running across consecutive shots).

1. Quiet rates. Each spatial detector's quiet detection probability, from a calibration block with
   high-activity shots trimmed.
2. Search. For every detector's neighbourhood (detectors within `neighbourhood` spacings), the detection
   count in a sliding window of W rounds is compared with its quiet mean and variance, both measured on the
   calibration block (so correlations between detectors are included): z = (sum - mean) / sd, and the
   largest z over neighbourhoods is the window's score; a local burst is not diluted by distant detectors. A window counts if z exceeds `z_threshold` and so do the `persist` - 1
   windows that follow it without overlap (a burst lasts many windows; a chance cluster of detections fills
   one); counted windows closer than `merge_gap` rounds form one event.
3. Per event, from the per-round, per-detector detections around it:
   - decay time tau: exponential fit of the excess count after its peak (least squares over a grid of tau);
     single events are noisy, so the summary also fits one tau to all events' curves aligned at their peaks;
   - footprint: centre at the excess-weighted centroid, decay length L of the per-detector excess with
     distance (least squares over a grid of L);
   - qubits affected: spatial detectors whose excess over the event exceeds 4 standard errors;
   - peak: the largest per-detector detection probability in the first tau rounds;
   - type split: the share of the excess on detectors that see X errors only, Z errors only, or both,
     found by injecting single-qubit X and Z errors into the circuit. Phase errors (Z) appear only on the
     detectors that see Z errors.
4. Summary: events per round and per second with an exact Poisson interval; the distributions of tau and
   L; 95% intervals over events (bootstrap) for the pooled decay time and the medians; each event's R^2
   for one exponential; and, on the pooled curve, one decay time against two (fast and slow, by BIC) with
   the share of the excess each carries. `to_burst` gives a stim_burst model whose simulated peak excess
   matches the measured median.
5. Calibration (`calibrate`): the raw decay time and footprint are biased by the circuit (detectors pool
   several qubits; strong bursts saturate). Simulating bursts with the fitted parameters on the same
   circuit measures that bias; the corrected values and their intervals come from those simulations.

Units: rounds and the circuit's coordinate units; give cycle_time_s and unit_mm to convert.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .stim_burst import detector_time


@dataclass
class DetectorGrid:
    """Detectors arranged by (spatial position, round)."""

    xy: np.ndarray  # S x 2 spatial positions
    index: np.ndarray  # R x S detector index, -1 where absent
    types: np.ndarray  # S: "X" (sees X errors only), "Z" (Z only), "XZ", or "" (unknown)

    @property
    def rounds(self) -> int:
        return self.index.shape[0]

    @classmethod
    def from_circuit(cls, circuit) -> DetectorGrid:
        coords = circuit.get_detector_coordinates()
        if len(coords) != circuit.num_detectors:
            raise ValueError("every detector needs coordinates (space..., time)")
        sp: dict[tuple[float, float], int] = {}
        rows: list[tuple[int, int, int]] = []
        for d, c in coords.items():
            c = list(c)
            t = int(round(detector_time(c)))
            key = (float(c[0]), float(c[1]) if len(c) > 2 else 0.0)
            sp.setdefault(key, len(sp))
            rows.append((d, sp[key], t))
        t0 = min(r[2] for r in rows)
        R = max(r[2] for r in rows) - t0 + 1
        idx = np.full((R, len(sp)), -1, dtype=int)
        for d, s, t in rows:
            idx[t - t0, s] = d
        xy = np.array(sorted(sp, key=lambda k: sp[k]), dtype=float)
        return cls(xy=xy, index=idx, types=_detector_types(circuit, idx))


NOISE = {
    "DEPOLARIZE1",
    "DEPOLARIZE2",
    "X_ERROR",
    "Y_ERROR",
    "Z_ERROR",
    "PAULI_CHANNEL_1",
    "PAULI_CHANNEL_2",
    "E",
    "CORRELATED_ERROR",
    "ELSE_CORRELATED_ERROR",
    "HERALDED_ERASE",
    "HERALDED_PAULI_CHANNEL_1",
}


MEAS = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}


def _detector_types(circuit, idx: np.ndarray) -> np.ndarray:
    """Which spatial detectors respond to X and to Z errors on data qubits: the circuit's noise is removed
    and one kind of single-qubit error is put on every data qubit at every round boundary. Data qubits are
    those measured least often (once, at the final readout, in a memory experiment); measure qubits, which
    are read out every round, would make every detector look sensitive to everything."""
    import stim

    from .stim_burst import _unrolled

    sees = {"X": np.zeros(idx.shape[1], bool), "Z": np.zeros(idx.shape[1], bool)}
    det_to_s = {int(d): s for s in range(idx.shape[1]) for d in idx[:, s] if d >= 0}
    counts = np.zeros(circuit.num_qubits, int)
    for inst in _unrolled(circuit):
        if inst.name in MEAS:
            for t in inst.targets_copy():
                if t.is_qubit_target:
                    counts[t.value] += 1
    used = np.nonzero(counts)[0]
    qubits = (
        [int(q) for q in used if counts[q] == counts[used].min()]
        if len(used)
        else list(range(circuit.num_qubits))
    )
    for kind in ("X", "Z"):
        probe = stim.Circuit()
        for inst in _unrolled(circuit):
            if inst.name in NOISE:
                continue
            probe.append(inst)
            if inst.name == "SHIFT_COORDS":
                probe.append(f"{kind}_ERROR", qubits, 1e-3)
        dem = probe.detector_error_model(allow_gauge_detectors=True)
        for inst in dem.flattened():
            if inst.type == "error":
                for t in inst.targets_copy():
                    if t.is_relative_detector_id() and t.val in det_to_s:
                        sees[kind][det_to_s[t.val]] = True
    return np.array(
        ["XZ" if a and b else "X" if a else "Z" if b else "" for a, b in zip(sees["X"], sees["Z"])]
    )


def iter_b8(path: str | Path, num_detectors: int, chunk_shots: int = 20000) -> Iterator[np.ndarray]:
    """Stream a Stim 'b8' shot file (one ceil(D/8)-byte little-endian record per shot) in chunks."""
    rec = (num_detectors + 7) // 8
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    n = len(mm) // rec
    for a in range(0, n, chunk_shots):
        b = min(n, a + chunk_shots)
        block = np.asarray(mm[a * rec : b * rec]).reshape(b - a, rec)
        yield np.unpackbits(block, axis=1, bitorder="little")[:, :num_detectors].astype(bool)


def iter_01(path: str | Path, chunk_shots: int = 20000) -> Iterator[np.ndarray]:
    """Stream a Stim '01' shot file (one line of 0/1 characters per shot)."""
    buf = []
    with open(path) as f:
        for line in f:
            buf.append(np.frombuffer(line.strip().encode(), dtype=np.uint8) == ord("1"))
            if len(buf) == chunk_shots:
                yield np.array(buf)
                buf = []
    if buf:
        yield np.array(buf)


PRE = 200  # rounds kept before an event's first flagged round


@dataclass
class BurstEvent:
    start: int  # global round index (shot * rounds + round) of the first flagged round
    end: int
    peak_z: float
    tau_rounds: float | None = None
    centre: tuple[float, float] | None = None
    length: float | None = None
    affected: int | None = None
    peak_probability: float | None = None
    excess_share: dict = field(default_factory=dict)
    curve: list = field(default_factory=list)  # excess detections per round from the peak on
    fit_r2: float | None = None  # share of the curve's variance the exponential explains


@dataclass
class FitConfig:
    window: int = 10
    z_threshold: float = 6.5  # in units of the calibrated (empirical) window standard deviation
    persist: int = 3  # non-overlapping windows in a row that must all exceed the threshold
    neighbourhood: float = 2.5  # search radius, in median nearest-neighbour detector spacings
    merge_gap: int = 500  # rounds; keep it a few decay times so a burst's tail is not a second event
    context_after: int = 3000  # rounds kept after an event's start for its fit
    calibration_shots: int = 20000
    calibration_rounds: int = (
        2_000_000  # cap on rounds used for quiet statistics (memory: shots x rounds x S)
    )
    # Footprint score. With detector_cap = c, each detector's own window z is capped at c before the
    # neighbourhood sums it, and that capped sum is standardised by its quiet mean and sd. A local excursion
    # on m detectors can then add at most about m * c, however strong it is, while a burst adds c from every
    # detector it raises. Real devices have short local excursions (one leaked or TLS-coupled qubit lights 2
    # or 3 detectors for tens of rounds) that are not quasiparticle bursts. None keeps the plain sum.
    detector_cap: float | None = None
    # Score. "window": sums over `window` rounds, which must stay high for `persist` windows in a row.
    # "matched": for each decay time tau in matched_taus (rounds), the detections of the following
    # matched_span * tau rounds weighted by exp(-k / tau): the matched filter for an exponentially decaying
    # excess, which uses a long burst's whole signal. The score is the largest over the taus; persistence is
    # built in, so `persist` and `window` are not used.
    score: str = "window"
    matched_taus: tuple = ()
    matched_span: float = 3.0


def _kernel_len(tau: float, span: float) -> int:
    return max(2, int(math.ceil(span * tau)))


def _forward(x: np.ndarray, tau: float, K: int) -> np.ndarray:
    """sum_{k<K} exp(-k / tau) x[i + k] for every i with i + K <= len(x) (rows: rounds)."""
    from scipy.signal import lfilter

    a = math.exp(-1.0 / tau)
    y = lfilter([1.0], [1.0, -a], x[::-1], axis=0)[::-1]  # y[i] = sum_{k>=0} a^k x[i + k]
    n = len(x) - K + 1
    if n <= 0:
        return np.zeros((0,) + x.shape[1:], y.dtype)
    tail = np.concatenate([y[K:], np.zeros((1,) + x.shape[1:], y.dtype)])  # y[i + K], 0 past the end
    return y[:n] - a**K * tail[:n]


def _backward(x: np.ndarray, tau: float) -> np.ndarray:
    """y[t] = exp(-1 / tau) y[t - 1] + x[t]: the matched filter's causal form, for live use."""
    from scipy.signal import lfilter

    return lfilter([1.0], [1.0, -math.exp(-1.0 / tau)], x, axis=0)


class BurstFinder:
    def __init__(self, grid: DetectorGrid, cfg: FitConfig | None = None):
        self.g, self.cfg = grid, cfg or FitConfig()
        if self.cfg.score not in ("window", "matched"):
            raise ValueError('FitConfig.score must be "window" or "matched"')
        if self.cfg.score == "matched" and (not self.cfg.matched_taus or min(self.cfg.matched_taus) <= 0):
            raise ValueError("score 'matched' needs matched_taus: one or more positive decay times in rounds")
        self.p0: np.ndarray | None = None
        self.events: list[BurstEvent] = []
        self._tail: np.ndarray | None = None  # last rounds of the previous chunk, for windows across chunks
        self._offset = 0  # global round index of the next chunk's first round
        self._open: list[dict] = []
        self.total_rounds = 0

    @property
    def matched(self) -> bool:
        return self.cfg.score == "matched"

    @property
    def W(self) -> int:
        """Rounds one score covers: the window, or the longest matched kernel."""
        if self.matched:
            return max(_kernel_len(t, self.cfg.matched_span) for t in self.cfg.matched_taus)
        return self.cfg.window

    @property
    def P(self) -> int:
        return 1 if self.matched else self.cfg.persist

    def _grid(self, det: np.ndarray) -> np.ndarray:
        """shots x D -> (shots * R) x S, rounds in time order, absent detectors as quiet."""
        R, S = self.g.index.shape
        out = np.zeros((det.shape[0], R, S), bool)
        ok = self.g.index >= 0
        out[:, ok] = det[:, self.g.index[ok]]
        return out.reshape(-1, S)

    def calibrate(self, det: np.ndarray) -> None:
        R = self.g.rounds
        det = det[: max(50, -(-self.cfg.calibration_rounds // R))]
        x = self._grid(det)
        per_shot = x.reshape(det.shape[0], R, -1).mean((1, 2))
        keep = per_shot <= np.quantile(per_shot, 0.99)  # trim any burst in the calibration block
        xs = x.reshape(det.shape[0], R, -1)[keep]
        inner = xs[:, 1:-1] if R > 2 else xs
        if not self.matched and inner.shape[1] < self.cfg.window:
            raise ValueError(
                f"each shot has {inner.shape[1]} rounds once its first and last are set aside, fewer "
                f"than the {self.cfg.window}-round search window: use a smaller window (at most "
                f"{inner.shape[1]}) or a circuit with more rounds"
            )
        self.p0 = np.clip(inner.mean((0, 1)), 1e-6, 0.5)
        # neighbourhoods: detectors within `neighbourhood` spacings of each detector (local search statistic)
        xy = self.g.xy
        dd = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
        nn = np.median(np.where(dd > 0, dd, np.inf).min(1)) if len(xy) > 1 else 1.0
        self.N = (dd <= self.cfg.neighbourhood * nn + 1e-9).astype(float)  # S x S
        # window sums inside shots: empirical mean and variance per neighbourhood include detector correlations
        W = min(self.cfg.window, inner.shape[1])
        loc = inner.astype(np.float32) @ self.N.astype(np.float32)  # shots x rounds x S
        cs = np.concatenate([np.zeros((len(loc), 1, loc.shape[2])), np.cumsum(loc, 1)], 1)
        ws = (cs[:, W:] - cs[:, :-W]).reshape(-1, loc.shape[2])
        self.w_mean, self.w_sd = ws.mean(0), np.sqrt(np.maximum(ws.var(0), 1e-9))
        # per-detector window statistics, for the footprint requirement
        one = inner.astype(np.float32)
        c1 = np.concatenate([np.zeros((len(one), 1, one.shape[2])), np.cumsum(one, 1)], 1)
        w1 = (c1[:, W:] - c1[:, :-W]).reshape(-1, one.shape[2])
        self.d_mean, self.d_sd = w1.mean(0), np.sqrt(np.maximum(w1.var(0), 1e-9))
        if self.cfg.detector_cap is not None:
            capped = np.minimum((w1 - self.d_mean) / self.d_sd, self.cfg.detector_cap) @ self.N
            self.c_mean, self.c_sd = capped.mean(0), np.sqrt(np.maximum(capped.var(0), 1e-9))
        if self.matched:
            self._calibrate_matched(inner.reshape(-1, inner.shape[2]).astype(np.float32))

    def _stats(self, v: np.ndarray) -> dict:
        """Standardisation for per-detector sums v (rounds x S): per detector, then the capped or plain
        neighbourhood sum."""
        st = {"d_mean": v.mean(0), "d_sd": np.sqrt(np.maximum(v.var(0), 1e-9))}
        if self.cfg.detector_cap is not None:
            n = np.minimum((v - st["d_mean"]) / st["d_sd"], self.cfg.detector_cap) @ self.N
        else:
            n = v @ self.N
        st["n_mean"], st["n_sd"] = n.mean(0), np.sqrt(np.maximum(n.var(0), 1e-9))
        return st

    def _calibrate_matched(self, cat: np.ndarray) -> None:
        """Statistics of each matched score on the joined calibration rounds (a kernel can be longer than
        a shot, so shots are taken as one stream, as the search takes them)."""
        self.m_stats, self.b_stats = [], []
        for tau in self.cfg.matched_taus:
            K = _kernel_len(tau, self.cfg.matched_span)
            if len(cat) < 3 * K:
                raise ValueError(
                    f"calibration has {len(cat)} rounds, too few for a {K}-round matched kernel; "
                    "raise calibration_rounds or use shorter matched_taus"
                )
            self.m_stats.append(self._stats(_forward(cat, tau, K)))
            burn = min(len(cat) // 2, int(5 * tau))
            self.b_stats.append(self._stats(_backward(cat, tau)[burn:]))

    def _z(self, v: np.ndarray, st: dict) -> np.ndarray:
        if self.cfg.detector_cap is not None:
            n = np.minimum((v - st["d_mean"]) / st["d_sd"], self.cfg.detector_cap) @ self.N
        else:
            n = v @ self.N
        return ((n - st["n_mean"]) / st["n_sd"]).max(-1)

    def feed(self, det: np.ndarray) -> None:
        if self.p0 is None:
            self.calibrate(det[: self.cfg.calibration_shots])
        assert self.p0 is not None
        x = self._grid(det)
        full = x if self._tail is None else np.vstack([self._tail, x])
        start = self._offset - (0 if self._tail is None else len(self._tail))
        W = self.W
        if len(full) >= W:
            z = self.window_scores(full)
            hits = np.nonzero(self.sustained(z) > self.cfg.z_threshold)[0]
            for h in hits:
                g = start + int(h)
                ev = self.events[-1] if self.events else None
                if ev is not None and g - ev.end <= self.cfg.merge_gap:
                    ev.end = max(ev.end, g + W - 1)
                    ev.peak_z = max(ev.peak_z, float(z[h]))
                else:
                    ev = BurstEvent(start=g, end=g + W - 1, peak_z=float(z[h]))
                    self.events.append(ev)
                    first = max(g - PRE, start)
                    self._open.append(
                        {
                            "ev": ev,
                            "rows": [],
                            "first": first,
                            "have": first,
                            "end": g + self.cfg.context_after,
                        }
                    )
        # collect context rounds [start - PRE, start + context_after) for open events, without duplicates
        still = []
        for o in self._open:
            lo, hi = max(o["have"], start), min(o["end"], start + len(full))
            if hi > lo:
                o["rows"].append(full[lo - start : hi - start])
                o["have"] = hi
            if o["have"] >= o["end"]:
                self._measure(o["ev"], np.vstack(o["rows"]), o["ev"].start - o["first"])
            else:
                still.append(o)
        self._open = still
        keep = max(W, PRE)
        self._tail = full[-keep:]
        self._offset += len(x)
        self.total_rounds += len(x)

    def window_scores(self, x: np.ndarray) -> np.ndarray:
        """Largest neighbourhood z of every W-round window starting at each round of x (rounds x S); with
        score "matched", the largest over matched_taus of the matched score starting at each round."""
        if self.matched:
            n = len(x) - self.W + 1
            xf = x.astype(np.float32)
            out = np.full(max(n, 0), -np.inf)
            for tau, st in zip(self.cfg.matched_taus, self.m_stats):
                K = _kernel_len(tau, self.cfg.matched_span)
                out = np.maximum(out, self._z(_forward(xf, tau, K), st)[:n])
            return out
        if len(x) < self.cfg.window:
            return np.zeros(0)
        from .burst_window import scores

        cap = self.cfg.detector_cap
        if cap is None:
            return scores(x, self.cfg.window, self.N, None, None, None, self.w_mean, self.w_sd)
        return scores(x, self.cfg.window, self.N, cap, self.d_mean, self.d_sd, self.c_mean, self.c_sd)

    def _window_scores_reference(self, x: np.ndarray) -> np.ndarray:
        """The original float64 arithmetic of the "window" score, kept to test the fast backends against."""
        W, S = self.cfg.window, x.shape[1]
        cs = np.concatenate([np.zeros((1, S)), np.cumsum(x.astype(float) @ self.N, 0)], 0)
        if self.cfg.detector_cap is None:
            return ((cs[W:] - cs[:-W] - self.w_mean) / self.w_sd).max(1)
        c1 = np.concatenate([np.zeros((1, S)), np.cumsum(x.astype(float), 0)], 0)
        zd = np.minimum((c1[W:] - c1[:-W] - self.d_mean) / self.d_sd, self.cfg.detector_cap)
        return ((zd @ self.N - self.c_mean) / self.c_sd).max(1)

    def sustained(self, z: np.ndarray) -> np.ndarray:
        """min of z over windows i, i + W, ..., i + (P - 1) W: above a threshold only if all of them are.
        A matched score already integrates over the burst, so it is returned as it is (P = 1)."""
        W, P = self.W, self.P
        if P == 1:
            return z
        n = len(z) - (P - 1) * W
        out = np.full(len(z), -np.inf)
        if n > 0:
            out[:n] = np.minimum.reduce([z[k * W : k * W + n] for k in range(P)])
        return out

    def finish(self) -> list[BurstEvent]:
        for o in self._open:
            if o["rows"]:
                self._measure(o["ev"], np.vstack(o["rows"]), o["ev"].start - o["first"])
        self._open = []
        return self.events

    def _measure(self, ev: BurstEvent, x: np.ndarray, pre: int) -> None:
        """x: rounds from `pre` before the event's first flagged round to context_after after it."""
        assert self.p0 is not None
        post = x[pre:].astype(float)
        if len(post) < 30:
            return
        exc_t = post.sum(1) - self.p0.sum()
        k = 25
        sm = np.convolve(exc_t, np.ones(k) / k, mode="valid")
        if len(sm) < 5:
            return
        pk = int(sm.argmax())
        # fit the raw excess from just after its largest value near the smoothed peak: smoothing over k rounds
        # would erase any component faster than k rounds, and the chosen maximum is high partly by chance
        pk = pk + int(np.argmax(exc_t[pk : pk + k])) + 1
        tail = exc_t[pk:]
        ev.curve = [float(v) for v in tail]
        tau_fit = _tau_fit(tail)
        if tau_fit is None:
            return
        ev.fit_r2 = exp_fit(tail)["r2"]
        ev.tau_rounds = tau_fit
        win = post[: max(10, int(round(2 * ev.tau_rounds)))]
        ex = win.mean(0) - self.p0
        se = np.sqrt(self.p0 * (1 - self.p0) / len(win))
        ev.affected = int((ex > 4 * se).sum())
        ev.peak_probability = float(post[: max(5, int(round(ev.tau_rounds)))].mean(0).max())
        w = np.clip(ex, 0, None)
        if w.sum() > 0:
            cxy = (w[:, None] * self.g.xy).sum(0) / w.sum()
            ev.centre = (float(cxy[0]), float(cxy[1]))
            dist = np.hypot(*(self.g.xy - cxy).T)
            lbest = None
            for L in np.geomspace(0.3, 50, 80):
                basis = np.exp(-dist / L)
                a = float(basis @ ex / (basis @ basis))
                r = float(((ex - a * basis) ** 2).sum())
                if lbest is None or r < lbest[0]:
                    lbest = (r, L)
            assert lbest is not None
            ev.length = float(lbest[1])
            tot = float(w.sum())
            ev.excess_share = {
                t or "unknown": float(w[self.g.types == t].sum() / tot) for t in sorted(set(self.g.types))
            }


def fit(
    circuit,
    chunks: Iterable[np.ndarray],
    cfg: FitConfig | None = None,
    cycle_time_s: float | None = None,
    unit_mm: float | None = None,
) -> dict:
    grid = DetectorGrid.from_circuit(circuit)
    f = BurstFinder(grid, cfg)
    shots = 0
    for ch in chunks:
        f.feed(ch)
        shots += len(ch)
    evs = [e for e in f.finish() if e.tau_rounds is not None]
    return summarize(evs, f.total_rounds, shots, grid, f.p0, cycle_time_s, unit_mm)


def _tau_fit(curve: np.ndarray) -> float | None:
    """Decay time of a * exp(-t / tau) + c fitted by least squares (c absorbs any baseline mismatch)."""
    if len(curve) < 5:
        return None
    tt = np.arange(len(curve))
    best = None
    for tau in np.geomspace(2, max(4.0, len(curve) / 2), 160):
        A = np.stack([np.exp(-tt / tau), np.ones_like(tt, dtype=float)], 1)
        coef, *_ = np.linalg.lstsq(A, curve, rcond=None)
        if coef[0] <= 0:
            continue
        r = float(((curve - A @ coef) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, tau)
    return None if best is None else float(best[1])


def exp_fit(curve: np.ndarray) -> dict:
    """a exp(-t / tau) + c by least squares over a grid of tau: tau, a, c, residual sum of squares, R^2."""
    curve = np.asarray(curve, float)
    tt = np.arange(len(curve))
    best = None
    for tau in np.geomspace(2, max(4.0, len(curve) / 2), 160):
        A = np.stack([np.exp(-tt / tau), np.ones(len(tt))], 1)
        coef, *_ = np.linalg.lstsq(A, curve, rcond=None)
        if coef[0] <= 0:
            continue
        r = float(((curve - A @ coef) ** 2).sum())
        if best is None or r < best[0]:
            best = (r, tau, coef)
    tot = float(((curve - curve.mean()) ** 2).sum()) or 1e-300
    if best is None:
        return {"tau": None, "a": None, "c": None, "rss": tot, "r2": 0.0}
    r, tau, coef = best
    return {"tau": float(tau), "a": float(coef[0]), "c": float(coef[1]), "rss": r, "r2": 1 - r / tot}


def two_exp_fit(curve: np.ndarray) -> dict:
    """a1 exp(-t / tau_fast) + a2 exp(-t / tau_slow) + c over a grid of (tau_fast < tau_slow), and its
    comparison with one exponential by BIC (Gaussian residuals; 5 against 3 parameters). The two-timescale
    model is preferred when it lowers BIC by more than 10, each component carries at least 10% of the
    excess, and the fast one lasts at least 2 rounds; a lone noisy point fits a very fast, tiny component."""
    curve = np.asarray(curve, float)
    n = len(curve)
    tt = np.arange(n)
    one = exp_fit(curve)
    grid = np.geomspace(1.5, max(4.0, n / 2), 40)
    best = None
    for i, t1 in enumerate(grid):
        e1 = np.exp(-tt / t1)
        for t2 in grid[i + 2 :]:
            A = np.stack([e1, np.exp(-tt / t2), np.ones(n)], 1)
            coef, *_ = np.linalg.lstsq(A, curve, rcond=None)
            if coef[0] <= 0 or coef[1] <= 0:
                continue
            r = float(((curve - A @ coef) ** 2).sum())
            if best is None or r < best[0]:
                best = (r, t1, t2, coef)

    def bic(rss, k):
        return n * math.log(max(rss, 1e-300) / n) + k * math.log(n)

    out: dict = {"one": one, "two": None, "delta_bic": None, "preferred": "one"}
    if best is not None and one["tau"] is not None:
        r, t1, t2, coef = best
        area1, area2 = coef[0] * t1, coef[1] * t2  # excess detections carried by each component
        share = float(area1 / (area1 + area2))
        out["two"] = {
            "tau_fast": float(t1),
            "tau_slow": float(t2),
            "a_fast": float(coef[0]),
            "a_slow": float(coef[1]),
            "share_fast": share,
            "rss": r,
        }
        out["delta_bic"] = bic(one["rss"], 3) - bic(r, 5)
        out["preferred"] = "two" if (out["delta_bic"] > 10 and 0.1 <= share <= 0.9 and t1 >= 2) else "one"
    return out


def _pooled_curve(evs: list[BurstEvent]) -> np.ndarray | None:
    curves = [np.asarray(e.curve) for e in evs if e.curve]
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.sum([c[:n] for c in curves], 0)


def rate_interval(k: int, exposure: float, level: float = 0.95) -> tuple[float, float]:
    """Exact (Garwood) interval for a Poisson rate: k events in `exposure` (rounds or seconds)."""
    from scipy.stats import chi2

    a = (1 - level) / 2
    lo = 0.0 if k == 0 else chi2.ppf(a, 2 * k) / 2
    hi = chi2.ppf(1 - a, 2 * (k + 1)) / 2
    return float(lo / exposure), float(hi / exposure)


def bootstrap_summary(evs: list[BurstEvent], n_boot: int = 500, seed: int = 0) -> dict:
    """95% intervals from resampling events with replacement, for the pooled decay time and the medians.
    These reflect event-to-event spread only; `calibrate` adds the estimator's bias and noise."""
    if len(evs) < 2:
        return {}
    rng = np.random.default_rng(seed)
    keys: dict[str, list] = {
        "tau_pooled_rounds": [],
        "length_units_median": [],
        "affected_median": [],
        "peak_probability_median": [],
    }
    for _ in range(n_boot):
        sample = [evs[i] for i in rng.integers(0, len(evs), len(evs))]
        keys["tau_pooled_rounds"].append(pooled_tau(sample))
        ls = [e.length for e in sample if e.length is not None]
        keys["length_units_median"].append(np.median(ls) if ls else None)
        keys["affected_median"].append(np.median([e.affected for e in sample if e.affected is not None]))
        keys["peak_probability_median"].append(
            np.median([e.peak_probability for e in sample if e.peak_probability is not None])
        )
    out = {}
    for k, v in keys.items():
        v = [x for x in v if x is not None and np.isfinite(x)]
        if v:
            out[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def pooled_tau(evs: list[BurstEvent]) -> float | None:
    """One decay time fitted to the events' excess curves, aligned at their peaks and summed."""
    c = _pooled_curve(evs)
    return None if c is None else _tau_fit(c)


def summarize(
    evs: list[BurstEvent],
    total_rounds: int,
    shots: int,
    grid: DetectorGrid,
    p0,
    cycle_time_s=None,
    unit_mm=None,
) -> dict:
    def q(vals):
        v = [x for x in vals if x is not None]
        return (
            None
            if not v
            else {
                "median": float(np.median(v)),
                "q25": float(np.percentile(v, 25)),
                "q75": float(np.percentile(v, 75)),
                "n": len(v),
            }
        )

    out = {
        "shots": shots,
        "rounds": total_rounds,
        "events": len(evs),
        "events_per_round": len(evs) / max(1, total_rounds),
        "quiet_detection_mean": None if p0 is None else float(np.mean(p0)),
        "tau_rounds": q([e.tau_rounds for e in evs]),
        "tau_pooled_rounds": pooled_tau(evs),
        "length_units": q([e.length for e in evs]),
        "affected_detectors": q([e.affected for e in evs]),
        "peak_probability": q([e.peak_probability for e in evs]),
        "excess_share": {
            k: float(np.mean([e.excess_share.get(k, 0.0) for e in evs]))
            for k in sorted({k for e in evs for k in e.excess_share})
        }
        if evs
        else {},
        "spatial_detectors": int(grid.xy.shape[0]),
        "event_list": [asdict(e) for e in evs],
    }
    pc = _pooled_curve(evs)
    out["timescales"] = None if pc is None else two_exp_fit(pc)
    out["fit_r2"] = q([e.fit_r2 for e in evs])
    out["intervals"] = bootstrap_summary(evs)
    out["events_per_round_ci95"] = list(rate_interval(len(evs), max(1, total_rounds)))
    if cycle_time_s:
        out["cycle_time_s"] = cycle_time_s
        out["tau_us"] = (
            None
            if out["tau_rounds"] is None
            else {k: (v * cycle_time_s * 1e6 if k != "n" else v) for k, v in out["tau_rounds"].items()}
        )
        out["events_per_second"] = len(evs) / max(1e-12, total_rounds * cycle_time_s)
        out["events_per_second_ci95"] = [r / cycle_time_s for r in out["events_per_round_ci95"]]
        if out["tau_pooled_rounds"] is not None:
            out["tau_pooled_us"] = out["tau_pooled_rounds"] * cycle_time_s * 1e6
        if "tau_pooled_rounds" in out["intervals"]:
            out["tau_pooled_us_ci95"] = [
                v * cycle_time_s * 1e6 for v in out["intervals"]["tau_pooled_rounds"]
            ]
    if unit_mm:
        out["unit_mm"] = unit_mm
        out["length_mm"] = (
            None
            if out["length_units"] is None
            else {k: (v * unit_mm if k != "n" else v) for k, v in out["length_units"].items()}
        )
    return out


def to_burst(summary: dict, circuit, onset: float = 0.0, shots: int = 4000, seed: int = 0):
    """A `stim_burst.Burst` with the fitted decay time and footprint, its depolarising strength calibrated by
    simulation so that the simulated peak detection probability matches the measured median."""
    from .stim_burst import Burst, add_burst

    if not summary["events"]:
        raise ValueError("no bursts in the data")
    grid = DetectorGrid.from_circuit(circuit)
    ev = summary["event_list"]
    cx = float(np.median([e["centre"][0] for e in ev if e["centre"]]))
    cy = float(np.median([e["centre"][1] for e in ev if e["centre"]]))
    tau = summary.get("tau_pooled_rounds") or summary["tau_rounds"]["median"]
    L = summary["length_units"]["median"]
    target = summary["peak_probability"]["median"]
    k = max(5, int(round(tau)))

    def peak(p):
        b = Burst(x=cx, y=cy, onset=onset, length=L, tau=tau, p_depol=p)
        det = add_burst(circuit, b).compile_detector_sampler(seed=seed).sample(shots)
        x = BurstFinder(grid)._grid(det).reshape(shots, grid.rounds, -1)
        r0 = int(onset) + 1
        return float(x[:, r0 : r0 + k].mean((0, 1)).max())

    lo, hi = 0.0, 0.5
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if peak(mid) < target else (lo, mid)
    return Burst(x=cx, y=cy, onset=onset, length=L, tau=tau, p_depol=(lo + hi) / 2)


def calibrated_summary(summary: dict, cal: dict) -> dict:
    """A copy of a fit summary with calibration's corrected decay time and footprint in place of the raw
    ones, marked as calibrated. Models made from it (to_burst, NoiseModel.from_fit) are the corrected ones;
    the raw values stay under "raw"."""
    out = dict(summary)
    out["raw"] = {
        "tau_pooled_rounds": summary.get("tau_pooled_rounds"),
        "length_units": summary.get("length_units"),
    }
    t, L = cal.get("tau_rounds"), cal.get("length_units")
    if t:
        out["tau_pooled_rounds"] = t["corrected"]
        out["tau_pooled_rounds_ci95"] = t["ci95"]
    if L:
        out["length_units"] = {
            **(summary.get("length_units") or {}),
            "median": L["corrected"],
            "ci95": L["ci95"],
        }
    v = dict(summary.get("validation") or {"status": "fitted, not validated"})
    v["calibrated"] = bool(t or L)
    out["validation"] = v
    return out


def synthetic_stream(
    circuit, shots: int, bursts: list, chunk_shots: int = 1000, seed: int = 0, reach_tau: float = 8.0
) -> Iterator[np.ndarray]:
    """Detection events of `shots` consecutive shots with bursts injected at known global rounds.

    `bursts`: stim_burst.Burst objects whose `onset` is a global round index (shot * rounds + round). Shots a
    burst reaches (up to reach_tau decay times after onset) are sampled one by one with the burst shifted
    into that shot's frame; the rest are sampled together from the quiet circuit. For validating `fit`.
    """
    from .stim_burst import add_burst

    R = DetectorGrid.from_circuit(circuit).rounds
    quiet = circuit.compile_detector_sampler(seed=seed)
    rng = np.random.default_rng(seed)
    for a in range(0, shots, chunk_shots):
        n = min(chunk_shots, shots - a)
        det = quiet.sample(n)
        for k in range(a, a + n):
            active = [
                b.shifted(k * R)
                for b in bursts
                if b.onset < (k + 1) * R and b.onset + reach_tau * b.tau > k * R
            ]
            if active:
                s = int(rng.integers(1 << 30))
                det[k - a] = add_burst(circuit, active).compile_detector_sampler(seed=s).sample(1)[0]
        yield det


def inject_stream(
    chunks: Iterable[np.ndarray],
    ideal_circuit,
    bursts: list,
    seed: int = 0,
    reach_tau: float = 8.0,
    stats: dict | None = None,
) -> Iterator[np.ndarray]:
    """Real detection events with simulated bursts added on top: a positive control in the device's own
    background. Each burst's detection flips are sampled from `ideal_circuit` (the same circuit with no
    noise) with the burst added, and XORed onto the real shots it reaches. This treats the burst's errors
    as independent of the device's other errors, which holds for flips at first order.

    `bursts`: stim_burst.Burst objects with `onset` a global round index (shot * rounds + round). Pass a dict
    as `stats` to count the flips added and the shots they touched: zero flips means nothing was injected."""
    from .stim_burst import add_burst

    R = DetectorGrid.from_circuit(ideal_circuit).rounds
    rng = np.random.default_rng(seed)
    k0 = 0
    for det in chunks:
        det = det.copy()
        for k in range(k0, k0 + len(det)):
            active = [
                b.shifted(k * R)
                for b in bursts
                if b.onset < (k + 1) * R and b.onset + reach_tau * b.tau > k * R
            ]
            if active:
                flips = (
                    add_burst(ideal_circuit, active)
                    .compile_detector_sampler(seed=int(rng.integers(1 << 30)))
                    .sample(1)[0]
                )
                det[k - k0] ^= flips.astype(det.dtype)
                if stats is not None:
                    stats["flips"] = stats.get("flips", 0) + int(flips.sum())
                    stats["shots"] = stats.get("shots", 0) + 1
        k0 += len(det)
        yield det


def null_threshold(
    circuit,
    target_rounds: float,
    false_alarms: float = 0.1,
    sim_shots: int = 4000,
    cfg: FitConfig | None = None,
    seed: int = 0,
) -> dict:
    """The search threshold expected to give `false_alarms` false events in `target_rounds` of burst-free data.

    Burst-free shots are simulated from `circuit`, so the answer is only as good as the circuit's noise model:
    real devices have rarer and slower correlated noise that the model may lack. The sustained score's
    exceedance rate per round is fitted by a straight line in log rate over its upper tail and extrapolated
    to the rate false_alarms / target_rounds.
    """
    from dataclasses import replace as _replace

    cfg = cfg or FitConfig()
    grid = DetectorGrid.from_circuit(circuit)
    f = BurstFinder(grid, cfg)
    sampler = circuit.compile_detector_sampler(seed=seed)
    f.calibrate(sampler.sample(min(cfg.calibration_shots, sim_shots)))
    scores, scores_all = [], []
    for a in range(0, sim_shots, 500):
        x = f._grid(sampler.sample(min(500, sim_shots - a)))
        sc = f.sustained(f.window_scores(x))
        scores_all.append(sc)
        scores.append(sc[np.isfinite(sc)])
    n = sum(len(x) for x in scores_all)
    sc = np.concatenate(scores)
    thr, slope = _tail_threshold(sc, n, false_alarms / target_rounds)
    return {
        "threshold": thr,
        "simulated_rounds": int(n),
        "target_rounds": float(target_rounds),
        "false_alarms": false_alarms,
        "tail_slope_per_z": float(slope),
        "max_simulated_score": float(sc.max()) if len(sc) else None,
        "config": asdict(_replace(cfg, z_threshold=thr)),
    }


def _tail_threshold(sc: np.ndarray, n_rounds: int, target_rate: float) -> tuple[float, float]:
    """Fit log(exceedance rate per round) linearly over the upper tail of the finite scores `sc` (out of
    n_rounds rounds; the rest scored -inf) and extrapolate to target_rate."""
    if len(sc) < 30:
        raise ValueError("too few finite scores to fit the tail; use more rounds")
    top = np.sort(sc)[-10]  # stop below the 10 largest: a few extreme windows do not steer it
    grid_t = np.linspace(np.quantile(sc, 0.99), top, 25)
    rate = np.array([(sc > t).sum() / n_rounds for t in grid_t])
    keep = rate > 0
    if keep.sum() < 3:
        raise ValueError("too few exceedances to fit the tail; use more rounds")
    slope, icept = np.polyfit(grid_t[keep], np.log(rate[keep]), 1)
    thr = float((math.log(target_rate) - icept) / slope) if slope < 0 else float("inf")
    return thr, float(slope)


CLEAR_AROUND = (
    500,
    3000,
)  # rounds before and after a high score that may not set the threshold it is judged by


def data_threshold(
    grid: DetectorGrid,
    chunks: Iterable[np.ndarray],
    target_rounds: float,
    false_alarms: float = 0.1,
    cfg: FitConfig | None = None,
    max_rounds: float = 2e7,
) -> dict:
    """The search threshold from the real data's own scores, for devices whose noise a simulated circuit
    does not capture. Bursts are rare (Google reports about one per 3e9 rounds), so the upper tail of the
    data's sustained scores, below its extreme values, is set by everything else the device does. That
    tail is extrapolated to false_alarms per target_rounds, as `null_threshold` does for simulated data.

    One burst supplies hundreds of high scores, enough to raise the threshold above itself. So the highest score is
    judged by the tail of the rounds away from it, and if it passes, those rounds are left out and the next highest is
    judged; `left_out` says how many were. Without such a score the threshold comes from every round. Use the larger
    of this and `null_threshold`."""
    from dataclasses import replace as _replace

    cfg = cfg or FitConfig()
    f = BurstFinder(grid, cfg)
    scores, n = [], 0
    for ch in chunks:
        if f.p0 is None:
            f.calibrate(ch[: cfg.calibration_shots])
        x = f._grid(ch)
        sc = f.sustained(f.window_scores(x))
        n += len(sc)
        scores.append(sc)
        if n >= max_rounds:
            break
    sc = np.concatenate(scores)
    rate, keep = false_alarms / target_rounds, np.ones(n, bool)

    def tail(rows):
        x = sc[rows]
        return _tail_threshold(x[np.isfinite(x)], len(x), rate)

    thr, slope = tail(keep)
    before, after = CLEAR_AROUND
    while True:
        k = int(np.argmax(np.where(keep, sc, -np.inf)))
        rest = keep.copy()
        rest[max(0, k - before) : k + after] = False
        if rest.sum() < n / 2:
            break
        try:
            without = tail(rest)
        except ValueError:  # too little left to judge by
            break
        if sc[k] <= without[0]:
            break
        keep, (thr, slope) = rest, without
    return {
        "threshold": thr,
        "data_rounds": int(n),
        "target_rounds": float(target_rounds),
        "false_alarms": false_alarms,
        "tail_slope_per_z": float(slope),
        "max_score": float(sc.max()),
        "left_out": int(n - keep.sum()),
        "finite_share": float(np.isfinite(sc).mean()) if n else 0.0,
        "config": asdict(_replace(cfg, z_threshold=thr)),
    }


def detection_power(
    circuit,
    template,
    strengths=(0.05, 0.1, 0.2, 0.3, 0.5),
    trials: int = 20,
    cfg: FitConfig | None = None,
    seed: int = 0,
) -> list[dict]:
    """Share of injected bursts the finder detects, by depolarising strength (each burst at a random
    position and onset in its own stretch of quiet shots). States the finder's sensitivity for a circuit."""
    from dataclasses import replace as _replace

    grid = DetectorGrid.from_circuit(circuit)
    R = grid.rounds
    rng = np.random.default_rng(seed)
    lo, hi = grid.xy.min(0), grid.xy.max(0)
    gap = int(max(40, 8 * template.tau // R + 4))  # shots per trial
    out = []
    for p in strengths:
        bursts = []
        for i in range(trials):
            x, y = rng.uniform(lo, hi)
            onset = (i * gap + gap // 2) * R + int(rng.integers(R))
            bursts.append(_replace(template, x=float(x), y=float(y), onset=float(onset), p_depol=p))
        cal = (cfg or FitConfig()).calibration_shots
        stream = synthetic_stream(
            circuit, trials * gap, bursts, chunk_shots=max(gap, 500), seed=int(rng.integers(1 << 30))
        )
        f = BurstFinder(grid, cfg)
        f.calibrate(circuit.compile_detector_sampler(seed=int(rng.integers(1 << 30))).sample(min(cal, 5000)))
        for ch in stream:
            f.feed(ch)
        evs = f.finish()
        found = sum(any(abs(e.start - b.onset) < max(50, 2 * template.tau) for e in evs) for b in bursts)
        out.append(
            {
                "p_depol": p,
                "detected": found / trials,
                "false_alarms": max(0, len(evs) - found),
                "rounds": trials * gap * R,
            }
        )
    return out


def read_shots(path: str | Path, num_bits: int, shots: Iterable[int]) -> np.ndarray:
    """Selected shots (by index in the file) from a Stim b8 or 01 shot file."""
    idx = sorted(set(int(s) for s in shots))
    path = Path(path)
    if path.suffix == ".b8":
        rec = (num_bits + 7) // 8
        mm = np.memmap(path, dtype=np.uint8, mode="r")
        n = len(mm) // rec
        idx = [i for i in idx if 0 <= i < n]
        rows = (
            np.stack([np.asarray(mm[i * rec : (i + 1) * rec]) for i in idx])
            if idx
            else np.zeros((0, rec), np.uint8)
        )
        return np.unpackbits(rows, axis=1, bitorder="little")[:, :num_bits].astype(bool)
    want, out = set(idx), {}
    with open(path) as f:
        for i, line in enumerate(f):
            if i in want:
                out[i] = np.frombuffer(line.strip().encode(), dtype=np.uint8) == ord("1")
            if len(out) == len(want):
                break
    return np.array([out[i] for i in idx if i in out]).reshape(-1, num_bits)


class StreamingBurstDetector:
    """Round-by-round form of the search, for use alongside a live decoder.

    After `calibrate`, call `push(round_bits)` once per QEC round with that round's detection events, one
    entry per spatial detector (in DetectorGrid order). It returns True from the round at which a burst is
    confirmed: the W-round window ending now and the P - 1 windows ending W, 2W, ... rounds earlier all
    exceed the threshold. That is the batch search's rule applied as data arrive, so a burst is confirmed
    P * W - 1 rounds after the start of the first qualifying window.

    Work per round: one sparse sum per neighbourhood (`ops_per_round` additions), one subtraction leaving
    the window, S comparisons and a lookup of P past flags. No matching is involved.
    """

    def __init__(self, finder: BurstFinder):
        if finder.p0 is None:
            raise ValueError("calibrate the finder first")
        self.cfg = finder.cfg
        self.finder = finder
        if finder.matched:
            self.y = np.zeros((len(self.cfg.matched_taus), len(finder.N)))
            self.a = np.array([math.exp(-1.0 / t) for t in self.cfg.matched_taus])
        self.nbrs = [np.nonzero(col)[0] for col in finder.N.T]  # detectors in each neighbourhood
        self.mean, self.sd = finder.w_mean, finder.w_sd
        self.d_mean, self.d_sd, self.N = finder.d_mean, finder.d_sd, finder.N
        self.c_mean, self.c_sd = getattr(finder, "c_mean", None), getattr(finder, "c_sd", None)
        W, S, P = self.cfg.window, len(self.nbrs), self.cfg.persist
        self.ring = np.zeros((W, S))
        self.sum = np.zeros(S)
        self.dring = np.zeros((W, S))
        self.dsum = np.zeros(S)
        self.flags = np.zeros((P - 1) * W + 1, bool)  # window-above-threshold history
        self.t = 0
        self.ops_per_round = int(sum(len(n) for n in self.nbrs))

    def push(self, bits: np.ndarray) -> bool:
        if self.finder.matched:
            # causal matched filter: y = a y + x per decay time; fires while the decayed sum is high. The
            # threshold is the batch search's, so false alarms are approximately, not exactly, as set.
            self.y = self.a[:, None] * self.y + np.asarray(bits, float)[None, :]
            self.t += 1
            burn = 5 * max(self.cfg.matched_taus)
            score = max(
                float(self.finder._z(self.y[k][None, :], st)[0]) for k, st in enumerate(self.finder.b_stats)
            )
            return self.t >= burn and score > self.cfg.z_threshold
        W, P = self.cfg.window, self.cfg.persist
        counts = np.array([bits[n].sum() for n in self.nbrs], float)
        slot = self.t % W
        self.sum += counts - self.ring[slot]
        self.ring[slot] = counts
        b = np.asarray(bits, float)
        self.dsum += b - self.dring[slot]
        self.dring[slot] = b
        self.t += 1
        if self.cfg.detector_cap is not None:
            zd = np.minimum((self.dsum - self.d_mean) / self.d_sd, self.cfg.detector_cap)
            score = float(((zd @ self.N - self.c_mean) / self.c_sd).max())
        else:
            score = float(((self.sum - self.mean) / self.sd).max())
        above = self.t >= W and score > self.cfg.z_threshold
        self.flags = np.roll(self.flags, 1)
        self.flags[0] = above
        return self.t >= P * W and bool(self.flags[[k * W for k in range(P)]].all())


def calibrate(
    summary: dict,
    circuit,
    reps: int = 6,
    steps: int = 2,
    cfg: FitConfig | None = None,
    seed: int = 0,
    shots_per_event: int | None = None,
    max_events: int | None = None,
) -> dict:
    """Bias-corrected decay time and footprint, with simulation-based 95% intervals.

    The fit's raw estimates are biased in ways that depend on the circuit: each detector pools several
    qubits, which widens the apparent footprint, and strong bursts saturate detection probabilities, which
    flattens the decay. Calibration measures that bias with the forward model. Bursts of a given shape, with
    the fitted strength (`to_burst`), are simulated at the fitted centres, as many as the data had, `reps`
    times, and fitted the same way; the mean fit minus the simulated value is the estimator's bias there.
    Because the bias depends on the true values, the correction is iterated: step 1 simulates at the raw
    estimate, each later step at the previous corrected value, and corrected = raw - bias. The 95% interval
    is the corrected value plus or minus t(0.975, reps - 1) * sd * sqrt(1 + 1 / reps), where sd is the
    spread of the last step's simulated fits: it covers the noise of finding and measuring a handful of
    events (sd) and of the bias estimate itself (sd / sqrt(reps)), with the t quantile for a spread
    measured from few simulations. With max_events, each simulation holds at most that many bursts, and
    the interval is narrowed by sqrt(simulated / data events), the usual scaling of a mean's noise.
    """
    from dataclasses import replace as _replace

    base = to_burst(summary, circuit, onset=10)
    centres = [e["centre"] for e in summary["event_list"] if e.get("centre")]
    n_data = max(2, len(centres))
    n = n_data if max_events is None else min(n_data, max(2, max_events))
    scale = math.sqrt(n / n_data)  # a fit to n_data events is this much less noisy than one to n
    R = DetectorGrid.from_circuit(circuit).rounds
    rng = np.random.default_rng(seed)
    raw = {"tau_rounds": float(base.tau), "length_units": float(base.length)}
    current = dict(raw)
    out: dict = {
        "reps": reps,
        "steps": steps,
        "events_per_rep": n,
        "events_in_data": n_data,
        "raw": dict(raw),
    }
    sims: dict[str, list[float]] = {}
    for _ in range(steps):
        sim = _replace(base, tau=current["tau_rounds"], length=current["length_units"])
        gap = shots_per_event or int(max(30, 10 * sim.tau / R + 10))
        c = cfg or FitConfig(context_after=int(min(3000, max(300, 12 * sim.tau))))
        sims = {"tau_rounds": [], "length_units": []}
        for _r in range(reps):
            bursts = []
            for i in range(n):
                cx, cy = centres[int(rng.integers(len(centres)))] if centres else (base.x, base.y)
                bursts.append(
                    _replace(
                        sim,
                        x=float(cx),
                        y=float(cy),
                        onset=float((gap // 2 + gap * i) * R + int(rng.integers(R))),
                    )
                )
            fs = fit(
                circuit,
                synthetic_stream(
                    circuit, gap * n + gap, bursts, chunk_shots=max(gap, 200), seed=int(rng.integers(1 << 30))
                ),
                c,
            )
            if fs["tau_pooled_rounds"] is not None:
                sims["tau_rounds"].append(fs["tau_pooled_rounds"])
            if fs["length_units"]:
                sims["length_units"].append(fs["length_units"]["median"])
        for key in current:
            if len(sims[key]) >= 2:
                current[key] = max(1e-6, raw[key] - (float(np.mean(sims[key])) - current[key]))
    from scipy.stats import t as student_t

    for key in current:
        v = sims.get(key, [])
        if len(v) >= 2:
            half = float(
                student_t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) * math.sqrt(1 + 1 / len(v)) * scale
            )
            out[key] = {
                "raw": raw[key],
                "corrected": current[key],
                "bias": raw[key] - current[key],
                "ci95": [current[key] - half, current[key] + half],
                "simulated_fits_last_step": [float(x) for x in v],
            }
    return out
