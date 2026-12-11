"""Bursts in qubit-array monitoring data: per-qubit error traces and particle-detector timestamps.

Many burst measurements do not run error correction. They repeat a cheap measurement on every qubit of an
array (a bit-flip check after preparing |0>, or a charge-parity measurement) and look for rounds in which
many qubits err at once, often next to a muon or gamma detector (Li et al., Nat. Commun. 16, 4677 (2025);
McEwen et al., Nat. Phys. 18, 107 (2022)). This module reads such a record and returns a burst catalogue in
physical units, and from it a `PhysicalBurst` preset or a `stim_burst.Burst` for any circuit:

1. Errors per round. `flips[r, q]` is 1 when qubit q erred in monitoring round r. A record of raw outcomes
   can be read either way: `mode="level"` takes a 1 as an error (bit-flip monitoring from |0>), and
   `mode="change"` takes a change from the previous round as an error (charge-parity jumps).
2. Search. The number of qubits in error per round is compared with its quiet level, as in
   `hold.own_data.find_bursts`: a burst is a run of rounds whose `window`-round mean stays `z` standard
   errors above quiet for `persist` rounds.
3. Per burst: onset and peak time, peak excess error probability per qubit and per round, which qubits it
   raised (Poisson excess of each qubit's errors inside the burst over its own quiet rate), their centroid,
   and an exponential decay length fitted to excess against distance from the centroid when coordinates
   are given. Each burst's recovery time is fitted when it spans enough rounds; a pooled recovery time is
   fitted to all bursts aligned at their peaks, which is what a short recovery (a few rounds) needs.
4. Sensors. Each burst is matched to particle-detector times within `coincidence_s` of its onset. The
   expected number of chance coincidences (sensor rate x window x bursts) is reported next to the count.

The catalogue is a measurement of the record. `to_preset` and `to_burst` convert it into the units of a
circuit with stated first-order assumptions: a qubit's excess error probability per monitoring round is
turned into a rate, then into an error probability per QEC cycle, and taken as a bit flip of a
depolarising channel (p_depol = 1.5 x flip probability). Use `burst_fit` on QEC detection events where
those exist; this module is for the experiments that come before them.

Input files (`load`): a .npz with `flips` (rounds x qubits, 0/1) or `outcomes` (with `mode`), and
optionally `coords_mm` (qubits x 2), `round_time_s` and `sensor_times_s`; or a .npy / .csv / .txt matrix of
0/1 with the round time given separately. Sensor times may also be a separate text file, one time per line,
in seconds from the first monitoring round.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .burst_presets import PhysicalBurst, Source
from .hold.own_data import Quiet, find_bursts, quiet_stats

# ---------------------------------------------------------------------------------------- input


@dataclass
class MonitoringRecord:
    """A monitoring record: which qubit erred in which round, where the qubits are, and sensor times."""

    flips: np.ndarray  # rounds x qubits, bool
    round_time_s: float
    coords_mm: np.ndarray | None = None  # qubits x 2
    sensor_times_s: np.ndarray | None = None  # seconds from the start of round 0
    name: str = "monitoring"

    def __post_init__(self):
        f = np.asarray(self.flips)
        if f.ndim != 2:
            raise ValueError("flips must be a rounds x qubits array")
        self.flips = f.astype(bool, copy=False)
        if not self.round_time_s > 0:
            raise ValueError("round_time_s must be positive")
        if self.coords_mm is not None:
            c = np.asarray(self.coords_mm, float)
            if c.shape != (self.qubits, 2):
                raise ValueError(f"coords_mm must be {self.qubits} x 2, got {c.shape}")
            self.coords_mm = c
        if self.sensor_times_s is not None:
            self.sensor_times_s = np.sort(np.asarray(self.sensor_times_s, float).ravel())

    @property
    def rounds(self) -> int:
        return int(self.flips.shape[0])

    @property
    def qubits(self) -> int:
        return int(self.flips.shape[1])

    @property
    def duration_s(self) -> float:
        return self.rounds * self.round_time_s

    def counts(self) -> np.ndarray:
        """Qubits in error per round."""
        return self.flips.sum(axis=1, dtype=np.int64)

    def pitch_mm(self) -> float | None:
        """Median nearest-neighbour distance between qubits."""
        if self.coords_mm is None or self.qubits < 2:
            return None
        c = self.coords_mm
        d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return float(np.median(d.min(axis=1)))


def errors_from_outcomes(outcomes: np.ndarray, mode: str = "level") -> np.ndarray:
    """Per-round errors from raw outcomes (rounds x qubits): `level` (a 1 is an error) or `change` (a change
    from the previous round is an error; round 0 counts as no error)."""
    o = np.asarray(outcomes).astype(bool)
    if mode == "level":
        return o
    if mode == "change":
        e = np.zeros_like(o)
        e[1:] = o[1:] != o[:-1]
        return e
    raise ValueError("mode must be 'level' or 'change'")


def _read_times(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p).astype(float).ravel()
    vals = []
    for line in p.read_text().splitlines():
        s = line.split("#")[0].strip().replace(",", " ").split()
        if s:
            vals.append(float(s[0]))
    return np.asarray(vals, float)


def load(
    path: str | Path,
    *,
    round_time_s: float | None = None,
    coords: str | Path | None = None,
    sensors: str | Path | None = None,
    mode: str | None = None,
) -> MonitoringRecord:
    """Read a monitoring record (see the module docstring for the formats). Arguments override the file."""
    p = Path(path)
    coords_mm = sensor_times = None
    rt = None
    if p.suffix == ".npz":
        z = np.load(p, allow_pickle=False)
        if "flips" in z:
            flips = z["flips"]
        elif "outcomes" in z:
            m = mode or (str(z["mode"]) if "mode" in z else "level")
            flips = errors_from_outcomes(z["outcomes"], m)
        else:
            raise ValueError(f"{p}: needs an array 'flips' or 'outcomes'")
        coords_mm = z["coords_mm"] if "coords_mm" in z else None
        sensor_times = z["sensor_times_s"] if "sensor_times_s" in z else None
        rt = float(z["round_time_s"]) if "round_time_s" in z else None
    elif p.suffix == ".npy":
        flips = np.load(p)
    elif p.suffix in (".csv", ".txt"):
        flips = np.loadtxt(p, delimiter="," if p.suffix == ".csv" else None, dtype=np.uint8, ndmin=2)
    else:
        raise ValueError(f"{p}: use .npz, .npy, .csv or .txt")
    if p.suffix != ".npz" and mode:
        flips = errors_from_outcomes(flips, mode)
    if coords is not None:
        cp = Path(coords)
        coords_mm = np.load(cp) if cp.suffix == ".npy" else np.loadtxt(cp, delimiter=",", ndmin=2)
    if sensors is not None:
        sensor_times = _read_times(sensors)
    rt = round_time_s if round_time_s is not None else rt
    if rt is None:
        raise ValueError("the round time is not in the file; give round_time_s")
    return MonitoringRecord(flips, rt, coords_mm, sensor_times, name=p.stem)


# ---------------------------------------------------------------------------------------- analysis


@dataclass
class MonitoredBurst:
    onset_s: float
    peak_s: float
    end_s: float
    peak_excess: float  # excess error probability per qubit per monitoring round at the peak (all qubits)
    peak_excess_affected: float | None  # the same over the qubits the burst raised
    recovery_s: float | None
    recovery_r2: float | None
    affected: int  # qubits whose errors inside the burst exceed their quiet rate (z > affected_z)
    affected_fraction: float
    centroid_mm: list[float] | None
    decay_length_mm: float | None
    sensor_coincident: bool | None
    sensor_offset_s: float | None  # nearest sensor time minus onset


def _pois_ci(k: int, level: float = 0.95) -> tuple[float, float]:
    from scipy.stats import chi2

    a = 1 - level
    lo = 0.0 if k == 0 else chi2.ppf(a / 2, 2 * k) / 2
    return float(lo), float(chi2.ppf(1 - a / 2, 2 * k + 2) / 2)


def _wilson(k: int, n: int, level: float = 0.95) -> list[float] | None:
    if n == 0:
        return None
    from scipy.stats import norm

    zq = norm.ppf(1 - (1 - level) / 2)
    p = k / n
    den = 1 + zq**2 / n
    c = (p + zq**2 / (2 * n)) / den
    h = zq * math.sqrt(p * (1 - p) / n + zq**2 / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def _exp_fit(y: np.ndarray, w: np.ndarray | None = None) -> tuple[float | None, float | None]:
    """Decay constant (in samples) of a positive series by weighted least squares on its log."""
    if len(y) < 3 or not np.all(y > 0):
        return None, None
    t = np.arange(len(y), dtype=float)
    ly = np.log(y)
    slope, icpt = np.polyfit(t, ly, 1, w=np.sqrt(y) if w is None else w)
    if slope >= 0:
        return None, None
    pred = icpt + slope * t
    r2 = float(1 - ((ly - pred) ** 2).sum() / max(((ly - ly.mean()) ** 2).sum(), 1e-12))
    return float(-1 / slope), r2


def _decay_length(r: np.ndarray, excess: np.ndarray) -> float | None:
    """Exponential decay length of excess against distance (weighted fit of log excess), or None."""
    ok = excess > 0
    if ok.sum() < 4 or np.ptp(r[ok]) <= 0:
        return None
    slope, _ = np.polyfit(r[ok], np.log(excess[ok]), 1, w=np.sqrt(excess[ok]))
    if slope >= 0:
        return math.inf  # no fall-off across the array: wider than the monitored region
    return float(-1 / slope)


@dataclass
class Catalogue:
    """Bursts found in one monitoring record, and their summary in physical units."""

    record: str
    rounds: int
    qubits: int
    round_time_s: float
    duration_s: float
    quiet_error_rate: float  # per qubit per round
    settings: dict
    bursts: list[MonitoredBurst]
    pooled_recovery_s: float | None
    pooled_recovery_r2: float | None
    pitch_mm: float | None
    sensor_events: int | None
    sensor_rate_per_s: float | None
    coincident: int | None
    chance_coincidences: float | None
    notes: list[str] = field(default_factory=list)

    # summaries ------------------------------------------------------------------------------------
    @property
    def rate_per_s(self) -> float:
        return len(self.bursts) / self.duration_s

    def rate_ci_per_s(self) -> list[float]:
        lo, hi = _pois_ci(len(self.bursts))
        return [lo / self.duration_s, hi / self.duration_s]

    def coincident_fraction(self) -> float | None:
        if self.coincident is None or not self.bursts:
            return None
        return self.coincident / len(self.bursts)

    def _median(self, key: str) -> float | None:
        v = [getattr(b, key) for b in self.bursts if getattr(b, key) is not None]
        v = [x for x in v if math.isfinite(x)]
        return float(np.median(v)) if v else None

    def summary(self) -> dict:
        n = len(self.bursts)
        lens = [b.decay_length_mm for b in self.bursts if b.decay_length_mm is not None]
        return {
            "bursts": n,
            "duration_s": self.duration_s,
            "rate_per_s": self.rate_per_s,
            "rate_ci_per_s": self.rate_ci_per_s(),
            "mean_interval_s": (self.duration_s / n) if n else None,
            "recovery_s_pooled": self.pooled_recovery_s,
            "recovery_s_median": self._median("recovery_s"),
            "peak_excess_median": self._median("peak_excess"),
            "peak_excess_affected_median": self._median("peak_excess_affected"),
            "affected_median": self._median("affected"),
            "affected_fraction_median": self._median("affected_fraction"),
            "decay_length_mm_median": (float(np.median(lens)) if lens else None),
            "wider_than_array": sum(1 for x in lens if not math.isfinite(x)),
            "quiet_error_rate": self.quiet_error_rate,
            "sensor_events": self.sensor_events,
            "coincident": self.coincident,
            "coincident_fraction": self.coincident_fraction(),
            "coincident_fraction_ci": (_wilson(self.coincident, n) if self.coincident is not None else None),
            "chance_coincidences": self.chance_coincidences,
        }

    # conversions ----------------------------------------------------------------------------------
    def flip_per_cycle(self, cycle_time_s: float, affected_only: bool = True) -> float:
        """Peak excess error probability per qubit in one QEC cycle (first order: a constant rate over
        the monitoring round, converted to the cycle)."""
        s = self.summary()
        p = s["peak_excess_affected_median"] if affected_only else None
        p = p if p is not None else s["peak_excess_median"]
        if p is None:
            raise ValueError("no bursts")
        p = min(max(p, 0.0), 0.999)
        rate = -math.log1p(-p) / self.round_time_s
        return float(-math.expm1(-rate * cycle_time_s))

    def to_preset(self, name: str | None = None, source: Source | None = None) -> PhysicalBurst:
        """A PhysicalBurst with this record's recovery time, extent and rate. Strength goes through
        `to_burst`, which needs the circuit's cycle time."""
        s = self.summary()
        decay = self.pooled_recovery_s or s["recovery_s_median"]
        L = s["decay_length_mm_median"]
        finite_L = L if (L is not None and math.isfinite(L)) else None
        notes = [
            f"{s['bursts']} bursts in {self.duration_s:.4g} s of monitoring ({self.qubits} qubits, "
            f"{self.round_time_s * 1e6:g} us rounds); rate {s['rate_per_s']:.3g}/s "
            f"[{s['rate_ci_per_s'][0]:.3g}, {s['rate_ci_per_s'][1]:.3g}].",
            f"Peak excess error probability per affected qubit and monitoring round: "
            f"{s['peak_excess_affected_median']}.",
        ]
        if s["wider_than_array"]:
            notes.append(
                f"{s['wider_than_array']} burst(s) showed no fall-off across the array: the extent is a "
                "lower bound set by the array size."
            )
        if self.coincident is not None:
            notes.append(
                f"{self.coincident} of {s['bursts']} bursts coincided with a sensor event "
                f"(about {self.chance_coincidences:.2g} expected by chance)."
            )
        return PhysicalBurst(
            name or f"{self.record}_monitoring",
            "fitted with breakwater.monitoring from qubit-array monitoring data",
            (source,) if source else (),
            decay_time_s=decay,
            footprint_mm=finite_L,
            footprint_qubits=None if finite_L is not None else s["affected_median"],
            pitch_mm=self.pitch_mm,
            rate_per_s=s["rate_per_s"] if s["bursts"] else None,
            notes=tuple(notes),
        )

    def to_burst(self, *, cycle_time_s: float, mm_per_unit: float, **kw):
        """A stim_burst.Burst in circuit units, with p_depol = 1.5 x the peak flip probability per cycle
        (a bit flip taken as the X part of a depolarising error; first order). Other keywords go to
        burst_presets.to_burst (x, y, onset, p_phase, ...)."""
        from .burst_presets import to_burst

        kw.setdefault("p_depol", min(0.75, 1.5 * self.flip_per_cycle(cycle_time_s)))
        return to_burst(self.to_preset(), cycle_time_s=cycle_time_s, mm_per_unit=mm_per_unit, **kw)

    # output ---------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        d["summary"] = self.summary()
        d["format"] = "breakwater.monitoring/1"
        return _finite(d)

    def report(self) -> str:
        s = self.summary()
        ms = 1e6
        lines = [
            f"# Burst catalogue: {self.record}",
            "",
            f"{self.qubits} qubits, {self.rounds:,} rounds of {self.round_time_s * ms:g} µs "
            f"({self.duration_s:.4g} s). Quiet error rate {self.quiet_error_rate:.3g} per qubit per round.",
            "",
            "| quantity | value |",
            "|---|---|",
            f"| bursts | {s['bursts']} |",
            f"| rate | {s['rate_per_s']:.3g} /s [{s['rate_ci_per_s'][0]:.3g}, {s['rate_ci_per_s'][1]:.3g}]"
            + (f"; mean interval {s['mean_interval_s']:.3g} s |" if s["mean_interval_s"] else " |"),
            "| recovery time (pooled) | "
            + (
                f"{self.pooled_recovery_s * ms:.3g} µs (R² {self.pooled_recovery_r2:.2f})"
                if self.pooled_recovery_s
                else "–"
            )
            + " |",
            "| recovery time (median of bursts) | "
            + (f"{s['recovery_s_median'] * ms:.3g} µs" if s["recovery_s_median"] else "–")
            + " |",
            "| qubits raised (median) | "
            + (f"{s['affected_median']:g} of {self.qubits}" if s["affected_median"] is not None else "–")
            + " |",
            "| peak excess error / affected qubit / round | "
            + (f"{s['peak_excess_affected_median']:.3g}" if s["peak_excess_affected_median"] else "–")
            + " |",
            "| decay length (median) | "
            + (
                "wider than the array"
                if s["decay_length_mm_median"] is not None and not math.isfinite(s["decay_length_mm_median"])
                else f"{s['decay_length_mm_median']:.3g} mm"
                if s["decay_length_mm_median"] is not None
                else "–"
            )
            + " |",
        ]
        if self.coincident is not None:
            ci = s["coincident_fraction_ci"]
            lines.append(
                f"| sensor-coincident | {self.coincident} of {s['bursts']}"
                + (f" ({s['coincident_fraction']:.0%}, 95% CI {ci[0]:.0%}–{ci[1]:.0%})" if ci else "")
                + f"; {self.chance_coincidences:.2g} expected by chance |"
            )
        lines += [
            "",
            "## Bursts",
            "",
            "| onset (s) | peak excess | raised | recovery | sensor |",
            "|---|---|---|---|---|",
        ]
        for b in self.bursts:
            lines.append(
                f"| {b.onset_s:.6f} | {b.peak_excess:.3g} | {b.affected} | "
                + (f"{b.recovery_s * ms:.3g} µs" if b.recovery_s else "–")
                + " | "
                + ("–" if b.sensor_coincident is None else "yes" if b.sensor_coincident else "no")
                + " |"
            )
        lines += ["", *self.notes]
        return "\n".join(lines) + "\n"

    def save(self, out: str | Path) -> Path:
        o = Path(out)
        o.mkdir(parents=True, exist_ok=True)
        (o / "catalogue.json").write_text(
            json.dumps(self.to_dict(), indent=1, default=_json_default, allow_nan=False)
        )
        (o / "catalogue.md").write_text(self.report())
        return o


def _finite(x):
    """JSON-safe copy: non-finite floats (an extent wider than the array) become None."""
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _json_default(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    raise TypeError(type(x))


def find(
    rec: MonitoringRecord,
    *,
    z: float = 6.0,
    window: int = 3,
    persist: int = 3,
    min_gap_s: float | None = None,
    fit_span_s: float | None = None,
    affected_z: float = 3.0,
    coincidence_s: float = 100e-6,
    quiet: np.ndarray | None = None,
) -> Catalogue:
    """Find bursts in a monitoring record and measure them (see the module docstring)."""
    rt = rec.round_time_s
    counts = rec.counts()
    q: Quiet = quiet_stats(counts, rec.qubits, quiet)
    min_gap = max(1, round((min_gap_s if min_gap_s is not None else 200 * rt) / rt))
    fit_span = max(8, round((fit_span_s if fit_span_s is not None else 300 * rt) / rt))
    found = find_bursts(counts, q, z=z, window=window, persist=persist, min_gap=min_gap, fit_span=fit_span)

    # per-qubit quiet rates, with burst rounds left out
    mask = np.ones(rec.rounds, bool)
    for b in found:
        mask[max(0, b.start - window) : b.end + window] = False
    qr = rec.flips[mask].mean(axis=0) if mask.any() else rec.flips.mean(axis=0)
    qr = np.maximum(qr, 0.5 / max(mask.sum(), 1))

    sensors = rec.sensor_times_s
    out: list[MonitoredBurst] = []
    aligned: list[np.ndarray] = []
    for b in found:
        lo, hi = b.start, max(b.end, b.peak + 1)
        n_r = hi - lo
        k = rec.flips[lo:hi].sum(axis=0)
        mu = qr * n_r
        zq = (k - mu) / np.sqrt(mu)
        hit = zq > affected_z
        excess = (k - mu) / n_r  # per round
        pk_lo = max(0, b.peak - window // 2)
        pk_hi = min(rec.rounds, pk_lo + window)
        peak_rows = rec.flips[pk_lo:pk_hi].mean(axis=0) - qr
        pe_aff = float(peak_rows[hit].mean()) if hit.any() else None
        cen = dl = None
        if rec.coords_mm is not None and hit.any():
            w = np.clip(excess, 0, None) * hit
            if w.sum() > 0:
                c = (rec.coords_mm * w[:, None]).sum(0) / w.sum()
                cen = [float(c[0]), float(c[1])]
                r = np.sqrt(((rec.coords_mm - c) ** 2).sum(1))
                dl = _decay_length(r, excess)
        # recovery from the raw counts after the peak (rounds, then seconds)
        raw_pk = lo + int(np.argmax(counts[lo : min(rec.rounds, b.peak + window + 1)]))
        seg = counts[raw_pk : min(rec.rounds, raw_pk + fit_span)].astype(float) - q.mean
        aligned.append(seg)
        stop = int(np.argmax(seg < 2 * q.sd)) if (seg < 2 * q.sd).any() else len(seg)
        tau_r, r2 = _exp_fit(seg[:stop])
        if tau_r is None and b.tau_rounds is not None:
            tau_r, r2 = b.tau_rounds, b.fit_r2
        coin = off = None
        if sensors is not None:
            onset = b.start * rt
            if len(sensors):
                j = int(np.searchsorted(sensors, onset))
                near = [sensors[i] for i in (j - 1, j) if 0 <= i < len(sensors)]
                dt = min(near, key=lambda s: abs(s - onset)) - onset
                off = float(dt)
                coin = bool(abs(dt) <= coincidence_s)
            else:
                coin = False
        out.append(
            MonitoredBurst(
                onset_s=b.start * rt,
                peak_s=raw_pk * rt,
                end_s=b.end * rt,
                peak_excess=float(b.peak_excess),
                peak_excess_affected=pe_aff,
                recovery_s=None if tau_r is None else tau_r * rt,
                recovery_r2=r2,
                affected=int(hit.sum()),
                affected_fraction=float(hit.mean()),
                centroid_mm=cen,
                decay_length_mm=dl,
                sensor_coincident=coin,
                sensor_offset_s=off,
            )
        )

    pooled = pooled_r2 = None
    if aligned:
        m = min(len(a) for a in aligned)
        mean = np.mean([a[:m] for a in aligned], axis=0)
        se = q.sd / math.sqrt(len(aligned))
        stop = int(np.argmax(mean < 2 * se)) if (mean < 2 * se).any() else m
        t, pooled_r2 = _exp_fit(mean[:stop])
        pooled = None if t is None else t * rt

    n_s: int | None = None
    s_rate: float | None = None
    coincident: int | None = None
    chance: float | None = None
    if sensors is not None:
        n_s = int(len(sensors))
        s_rate = n_s / rec.duration_s
        coincident = sum(1 for b in out if b.sensor_coincident)
        chance = s_rate * 2 * coincidence_s * len(out)
    notes = [
        "Recovery times are exponential fits to the excess of qubits in error after each peak; the pooled "
        "value fits all bursts aligned at their peaks. Recovery shorter than about three monitoring rounds "
        "is not resolved.",
        "A qubit is 'raised' when its errors inside the burst exceed its own quiet rate by "
        f"{affected_z:g} Poisson standard deviations.",
    ]
    return Catalogue(
        record=rec.name,
        rounds=rec.rounds,
        qubits=rec.qubits,
        round_time_s=rt,
        duration_s=rec.duration_s,
        quiet_error_rate=float(q.rate),
        settings={
            "z": z,
            "window": window,
            "persist": persist,
            "min_gap_rounds": min_gap,
            "fit_span_rounds": fit_span,
            "affected_z": affected_z,
            "coincidence_s": coincidence_s,
        },
        bursts=out,
        pooled_recovery_s=pooled,
        pooled_recovery_r2=pooled_r2,
        pitch_mm=rec.pitch_mm(),
        sensor_events=n_s,
        sensor_rate_per_s=s_rate,
        coincident=coincident,
        chance_coincidences=chance,
        notes=notes,
    )


# ---------------------------------------------------------------------------------------- synthetic


def synthetic(
    *,
    rows: int = 5,
    cols: int = 6,
    pitch_mm: float = 1.0,
    round_time_s: float = 5.6e-6,
    duration_s: float = 2.0,
    quiet_rate: float = 0.02,
    bursts: int = 8,
    recovery_s: float = 21e-6,
    peak_excess: float = 0.5,
    length_mm: float = 6.0,
    sensor_fraction: float = 0.25,
    sensor_rate_per_s: float = 5.0,
    seed: int = 0,
) -> MonitoringRecord:
    """A synthetic monitoring record in the shape of Li et al. 2025 (a grid of qubits at 1 mm, 5.6 µs rounds,
    about 21 µs recovery), with exponentially decaying bursts at random centres and a particle detector that
    fires at a `sensor_fraction` of the bursts plus background counts."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:rows, 0:cols]
    coords = np.c_[xx.ravel(), yy.ravel()].astype(float) * pitch_mm
    nq, nr = len(coords), int(round(duration_s / round_time_s))
    tau_r = recovery_s / round_time_s
    p = np.full((nr, nq), quiet_rate)
    starts = np.sort(rng.choice(np.arange(200, nr - 200), size=bursts, replace=False))
    centres = coords[rng.integers(nq, size=bursts)]
    span = int(10 * tau_r) + 2
    for s, c in zip(starts, centres, strict=True):
        dist = np.sqrt(((coords - c) ** 2).sum(1))
        amp = peak_excess * np.exp(-dist / length_mm) * rng.uniform(0.8, 1.2)
        t = np.arange(min(span, nr - s))
        p[s : s + len(t)] += np.exp(-t / tau_r)[:, None] * amp[None, :]
    flips = rng.random((nr, nq)) < np.clip(p, 0, 1)
    flagged = starts[rng.random(bursts) < sensor_fraction] * round_time_s
    background = rng.uniform(0, duration_s, size=rng.poisson(sensor_rate_per_s * duration_s))
    sensors = np.sort(np.r_[flagged + rng.uniform(-5e-6, 5e-6, size=len(flagged)), background])
    return MonitoringRecord(flips, round_time_s, coords, sensors, name="synthetic")
