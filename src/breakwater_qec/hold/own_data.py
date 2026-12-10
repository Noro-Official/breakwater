"""Would holding the merge have helped on your device? Run the hold on your own detection-event data.

Input is a time-ordered record of syndrome detection events from your device: per-round detection counts
on one timeline (a NumPy array, or a Stim detection-event file with its circuit). The assessment

1. finds bursts in the counts against a quiet baseline and fits each one's decay time and peak strength
   (excess detection probability per detector at the peak);
2. calibrates the syndrome-only `DetectionCountTrigger` on quiet stretches to a false-trigger rate, and
   measures how many of your bursts it would have caught in time to hold;
3. replays bursts like yours on a lattice-surgery CNOT under Breakwater's open burst model (Stim and
   PyMatching, independent of PACER's simulator), under the standard and the held schedule, with a
   matching decoder told nothing about the burst. Each replayed burst has your burst's decay time, and
   strength set so that its peak excess detection probability matches the one you measured;
4. says whether the hold would have helped: the held/standard failure ratio with a burst-bootstrap
   interval, for always holding on a flagged burst and for holding only when the trigger fires.

What it cannot do: your counts come from the standard schedule only, so step 3 is a model of what the hold
would have done to bursts with your measured decay and strength, not a measurement. Burst footprint and
dephasing are not measured from counts; they are inputs (defaults: a near-global burst, no extra dephasing).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from breakwater_qec.hold.schedule import (
    DEFAULT_HOLD,
    BurstConditions,
    CnotSchedule,
    DetectionCountTrigger,
    regime,
)

# ---------------------------------------------------------------------------------------- loading


def counts_from_detections(
    detections: np.ndarray, detector_rounds: np.ndarray, rounds_per_shot: int | None = None
) -> np.ndarray:
    """Per-round detection counts on one timeline from per-shot detection events.

    detections: (shots, detectors) booleans, shots in time order. detector_rounds: the round of each
    detector within a shot. Returns counts of length shots * rounds_per_shot."""
    det = np.asarray(detections, dtype=bool)
    r = np.asarray(detector_rounds, dtype=int)
    R = int(rounds_per_shot or (r.max() + 1))
    out = np.zeros((det.shape[0], R), dtype=np.int64)
    for k in range(R):
        m = r == k
        if m.any():
            out[:, k] = det[:, m].sum(axis=1)
    return out.reshape(-1)


def detector_rounds_from_circuit(circuit) -> tuple[np.ndarray, int]:
    """Round of each detector from a Stim circuit's detector coordinates (last coordinate = time), and the
    number of syndrome detectors per round (the most common count). Final data-measurement detectors share
    the last round with the final syndrome round and are kept."""
    coords = circuit.get_detector_coordinates()
    t = np.asarray([coords[i][-1] if coords[i] else 0 for i in range(circuit.num_detectors)], float)
    rounds = np.unique(t, return_inverse=True)[1]
    per = np.bincount(rounds)
    return rounds, int(np.bincount(per).argmax())


def load_counts(
    path: str | Path,
    circuit: str | Path | None = None,
    fmt: str = "b8",
) -> tuple[np.ndarray, int | None]:
    """Counts from a file: .npy / .npz (array "counts") / .txt / .csv of per-round counts, or a Stim
    detection-event file (b8 or 01) read with its circuit. Returns (counts, detectors per round or None)."""
    p = Path(path)
    if circuit is not None:
        import stim  # noqa: PLC0415

        from breakwater_qec.datasets import read_events  # noqa: PLC0415

        c = stim.Circuit.from_file(str(circuit))
        rounds, per = detector_rounds_from_circuit(c)
        if fmt == "01" and p.suffix != ".01":
            raise ValueError("format 01 needs a .01 file")
        chunks = [counts_from_detections(x, rounds) for x in read_events(p, c.num_detectors)]
        return np.concatenate(chunks), per
    if p.suffix == ".npy":
        return np.load(p).reshape(-1), None
    if p.suffix == ".npz":
        z = np.load(p)
        return z["counts"].reshape(-1), int(z["detectors_per_round"]) if "detectors_per_round" in z else None
    return np.loadtxt(p, delimiter="," if p.suffix == ".csv" else None).reshape(-1), None


# ---------------------------------------------------------------------------------------- bursts


@dataclass
class Quiet:
    """Quiet-baseline statistics of per-round counts."""

    mean: float
    sd: float
    detectors_per_round: int

    @property
    def rate(self) -> float:
        return self.mean / self.detectors_per_round


def quiet_stats(counts: np.ndarray, detectors_per_round: int, quiet: np.ndarray | None = None) -> Quiet:
    """Mean and sd of quiet counts: from a separate quiet record if given, else robustly (median and the
    median absolute deviation) from the data itself, which bursts occupy only a small part of."""
    if quiet is not None:
        q = np.asarray(quiet, float)
        return Quiet(float(q.mean()), float(q.std() or 1.0), detectors_per_round)
    c = np.asarray(counts, float)
    med = float(np.median(c))
    mad = float(np.median(np.abs(c - med))) * 1.4826
    keep = c[np.abs(c - med) < 5 * max(mad, 1.0)]
    return Quiet(float(keep.mean()), float(keep.std() or 1.0), detectors_per_round)


@dataclass
class FoundBurst:
    start: int  # first round on the timeline where the smoothed excess crossed the threshold
    peak: int
    end: int
    peak_excess: float  # excess detection probability per detector at the peak (3-round mean)
    tau_rounds: float | None
    fit_r2: float | None


def find_bursts(
    counts: np.ndarray,
    quiet: Quiet,
    z: float = 6.0,
    window: int = 3,
    persist: int = 3,
    min_gap: int = 200,
    fit_span: int = 300,
) -> list[FoundBurst]:
    """Bursts: runs where the `window`-round mean count stays `z` standard errors above quiet for `persist`
    rounds. Each burst's decay time is fitted by least squares on the log of its excess from the peak on,
    until the excess first drops below two standard errors."""
    c = np.asarray(counts, float)
    k = np.ones(window) / window
    sm = np.convolve(c, k, mode="same")
    se = quiet.sd / np.sqrt(window)
    hot = (sm - quiet.mean) > z * se
    out: list[FoundBurst] = []
    i, n = 0, len(c)
    while i < n:
        if not hot[i]:
            i += 1
            continue
        j = i
        while j < n and hot[j]:
            j += 1
        if j - i >= persist:
            seg_end = min(n, i + fit_span)
            pk = i + int(np.argmax(sm[i:seg_end]))
            ex = sm[pk:seg_end] - quiet.mean
            stop = int(np.argmax(ex < 2 * se)) if (ex < 2 * se).any() else len(ex)
            y = ex[:stop]
            tau, r2 = None, None
            if stop >= 4 and np.all(y > 0):
                t = np.arange(stop)
                slope, icpt = np.polyfit(t, np.log(y), 1, w=np.sqrt(y))
                if slope < 0:
                    tau = float(-1 / slope)
                    pred = icpt + slope * t
                    ly = np.log(y)
                    r2 = float(1 - ((ly - pred) ** 2).sum() / max(((ly - ly.mean()) ** 2).sum(), 1e-12))
            end = pk + stop
            out.append(
                FoundBurst(i, pk, end, float((sm[pk] - quiet.mean) / quiet.detectors_per_round), tau, r2)
            )
            i = max(end, i + min_gap)
        else:
            i = j
    return out


# ---------------------------------------------------------------------------------------- trigger


def gate_statistic_quiet(
    counts: np.ndarray, schedule: CnotSchedule, trigger: DetectionCountTrigger, exclude: list[FoundBurst]
) -> np.ndarray:
    """The trigger statistic over consecutive non-overlapping gate-length stretches of the timeline, with
    stretches that touch a found burst left out."""
    L = trigger.decision_round(schedule) + 1
    c = np.asarray(counts, np.int64)
    bad = np.zeros(len(c), bool)
    for b in exclude:
        bad[max(0, b.start - L) : b.end + L] = True
    m = len(c) // L
    segs = c[: m * L].reshape(m, L)
    ok = ~bad[: m * L].reshape(m, L).any(axis=1)
    return trigger.statistic(segs[ok], schedule)


def trigger_catches(
    counts: np.ndarray, schedule: CnotSchedule, trigger: DetectionCountTrigger, bursts: list[FoundBurst]
) -> np.ndarray:
    """Whether the trigger fires for each burst when the burst begins as in the published geometry (onset two
    rounds before the ZZ merge): the gate's statistic is read on the rounds leading up to the decision
    round, onset + d - 1."""
    L = trigger.decision_round(schedule) + 1
    lead = trigger.decision_round(schedule) - schedule.default_onset
    c = np.asarray(counts, np.int64)
    fired = []
    for b in bursts:
        stop = min(len(c), b.start + lead + 1)
        seg = c[max(0, stop - L) : stop]
        seg = np.pad(seg, (L - len(seg), 0))
        fired.append(bool(trigger.fires(seg[None, :], schedule)[0]))
    return np.asarray(fired, bool)


# ---------------------------------------------------------------------------------------- replay


@dataclass
class ReplayConfig:
    distance: int = 9
    hold: int = DEFAULT_HOLD
    p: float = 1e-3
    shots: int = 2000
    max_bursts: int = 24
    length_mm: float = 20.0  # footprint of the replayed burst; the default covers the whole CNOT
    q_phi: float = 0.0  # extra burst dephasing per round at the peak, as in the paper's q_phi
    data_factor: float = 0.1
    seed: int = 2026121001


def _cnot(distance: int, hold: int):
    from breakwater_qec import operations as ops  # noqa: PLC0415

    return ops.cnot(distance, pre=distance + 1, gap=0, post=distance, hold=hold)


class _Replay:
    """Compiled standard and held CNOTs and their burst-unaware decoders, built once."""

    PREP = {"A": "X"}
    MEASURE = {"A": "Z"}

    def __init__(self, cfg: ReplayConfig):
        from breakwater_qec.open_model.compile import compile_operation  # noqa: PLC0415

        self.cfg = cfg
        self.ops = {"normal": _cnot(cfg.distance, 0), "held": _cnot(cfg.distance, cfg.hold)}
        self.compiled = {
            (a, b): compile_operation(op, b, prep=self.PREP, measure=self.MEASURE)
            for a, op in self.ops.items()
            for b in ("Z", "X")
        }
        self._dec: dict = {}
        op = self.ops["normal"]
        xy = np.asarray([op.coordinates[q] for q in op.sites], float)
        self.centre_mm = tuple((xy.mean(axis=0) * 1.15 / 2.0).tolist())
        self.data_sites = frozenset(q for q in op.sites if op.role[q] == "data")

    def decoder(self, arm: str, basis: str):
        import pymatching  # noqa: PLC0415

        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        if (arm, basis) not in self._dec:
            c = add_noise(self.compiled[(arm, basis)], self.cfg.p)
            self._dec[(arm, basis)] = pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
            )
        return self._dec[(arm, basis)]

    def burst(self, tau: float, scale: float):
        from breakwater_qec.open_model.noise import Burst  # noqa: PLC0415

        onset = self.cfg.distance - 1
        return Burst(
            x_mm=self.centre_mm[0],
            y_mm=self.centre_mm[1],
            onset=onset,
            length_mm=self.cfg.length_mm,
            tau_rounds=float(tau),
            duration_rounds=10_000,
            p_data=scale,
            p_ancilla=scale,
            p_report=scale,
            data_factor=self.cfg.data_factor,
            p_phase=self.cfg.q_phi,
            data_sites=self.data_sites,
        )

    def peak_excess(self, scale: float, shots: int = 256) -> float:
        """Excess detection probability per syndrome detector in the round after onset (before the merge),
        under the standard schedule, Z basis."""
        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        co = self.compiled[("normal", "Z")]
        circ: Any = co.circuit
        onset = self.cfg.distance - 1
        coords = circ.get_detector_coordinates()
        t = np.asarray([coords[i][-1] if coords[i] else -1 for i in range(circ.num_detectors)])
        sel = t == onset + 1
        if not sel.any():  # detector time coordinates not set: use the detector order
            raise RuntimeError("compiled circuit has no time coordinates on its detectors")
        base = add_noise(co, self.cfg.p).compile_detector_sampler(seed=1).sample(shots)[:, sel].mean()
        c = add_noise(co, self.cfg.p, self.burst(1e9, scale))
        return float(c.compile_detector_sampler(seed=2).sample(shots)[:, sel].mean() - base)

    def match_strength(self, target: float, iters: int = 10) -> float:
        """Burst scale whose peak excess detection probability matches the measured one (bisection)."""
        lo, hi = 0.0, 0.5
        if self.peak_excess(hi) < target:
            return hi
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            if self.peak_excess(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def failures(self, tau: float, scale: float, seed: int) -> dict:
        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        out = {}
        b = self.burst(tau, scale)
        for arm in ("normal", "held"):
            tot = 0
            for k, basis in enumerate(("Z", "X")):
                c = add_noise(self.compiled[(arm, basis)], self.cfg.p, b)
                det, obs = c.compile_detector_sampler(seed=seed + k).sample(
                    self.cfg.shots, separate_observables=True
                )
                tot += int((self.decoder(arm, basis).decode_batch(det) != obs).any(axis=1).sum())
            out[arm] = tot
        return out


def _ratio_text(r: dict) -> str:
    """A ratio and its interval, or 'undefined' when the standard schedule had no failures."""
    if r.get("ratio") is None:
        return "undefined (no standard-schedule failures)"
    lo, hi = r["ratio_95pct"]
    return f"{r['ratio']:.3g} [{lo:.3g}, {hi:.3g}]"


def _ratio_ci(normal: np.ndarray, held: np.ndarray, reps: int = 20000, seed: int = 0) -> list[float]:
    from breakwater_qec.hold.analysis import paired_ratio_interval  # noqa: PLC0415

    draws = np.random.default_rng(seed).integers(0, len(normal), size=(reps, len(normal)))
    return paired_ratio_interval(np.asarray(normal, float), np.asarray(held, float), draws)


# ---------------------------------------------------------------------------------------- assessment


@dataclass
class Assessment:
    rounds: int
    quiet: Quiet
    bursts: list[FoundBurst]
    trigger: DetectionCountTrigger | None
    quiet_false_trigger: float | None
    fired: list[bool]
    replay: dict | None
    regime_report: str
    config: dict = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if not self.bursts:
            return "NO BURSTS FOUND"
        if not self.replay:
            return "NOT REPLAYED"
        lo, hi = self.replay["always"]["ratio_95pct"]
        if hi < 1:
            return "HOLD HELPS"
        if lo > 1:
            return "HOLD HARMS"
        return "NO RESOLVED EFFECT"

    def to_dict(self) -> dict:
        return {
            "rounds": self.rounds,
            "quiet": asdict(self.quiet),
            "bursts": [asdict(b) for b in self.bursts],
            "trigger": asdict(self.trigger) if self.trigger else None,
            "quiet_false_trigger_per_gate": self.quiet_false_trigger,
            "trigger_fired": self.fired,
            "replay": self.replay,
            "verdict": self.verdict,
            "regime": self.regime_report,
            "config": self.config,
        }

    def report(self) -> str:
        taus = [b.tau_rounds for b in self.bursts if b.tau_rounds]
        lines = [
            f"{self.rounds:,} rounds; quiet {self.quiet.mean:.2f} detections/round "
            f"({self.quiet.rate:.2%} per detector, {self.quiet.detectors_per_round} detectors/round)",
            f"bursts found: {len(self.bursts)}"
            + (
                f"; decay time median {np.median(taus):.1f} rounds [{min(taus):.1f}, {max(taus):.1f}]; "
                f"peak excess median {np.median([b.peak_excess for b in self.bursts]):.3f} per detector"
                if taus
                else ""
            ),
        ]
        if self.trigger is not None:
            lines.append(
                f"trigger: threshold {self.trigger.threshold} ({self.quiet_false_trigger:.2%} quiet false "
                f"triggers per gate); fires in time on {np.mean(self.fired):.0%} of bursts"
                if self.fired
                else f"trigger: threshold {self.trigger.threshold}"
            )
        if self.replay:
            r = self.replay
            a, t = r["always"], r["triggered"]
            lines += [
                f"replay (open burst model, d = {r['distance']}, hold {r['hold']} rounds, "
                f"{r['bursts']} bursts x {r['shots_per_basis']} shots per basis and schedule):",
                f"  always hold on a flagged burst: held/standard {_ratio_text(a)} "
                f"({a['held']} vs {a['normal']} failures)",
                f"  hold when the trigger fires:    held/standard {_ratio_text(t)}",
            ]
        lines += [f"VERDICT: {self.verdict}", self.regime_report]
        lines.append(
            "The replay is a model of bursts with your measured decay and strength, not a measurement of the "
            "hold on your device."
        )
        return "\n".join(lines)


def assess(
    counts: np.ndarray,
    detectors_per_round: int,
    quiet: np.ndarray | None = None,
    distance: int = 9,
    hold: int = DEFAULT_HOLD,
    max_false_trigger: float = 0.01,
    replay: ReplayConfig | bool | None = True,
    z: float = 6.0,
    progress=None,
) -> Assessment:
    """Assess the hold on your own per-round detection counts (see the module docstring).

    counts: per-round detection counts on one time-ordered timeline. detectors_per_round: syndrome
    detectors per round. quiet: optional separate burst-free record for the baseline. replay: a
    ReplayConfig, True for the defaults at this distance and hold, or False to skip the simulation (it needs
    stim and pymatching)."""
    c = np.asarray(counts).reshape(-1)
    q = quiet_stats(c, detectors_per_round, quiet)
    bursts = find_bursts(c, q, z=z)
    sched = CnotSchedule(distance)
    probe = DetectionCountTrigger(threshold=0)
    # burst positions belong to `counts`: exclude them only when calibrating on that same timeline
    if quiet is None:
        stat = gate_statistic_quiet(c, sched, probe, bursts)
    else:
        stat = gate_statistic_quiet(np.asarray(quiet).reshape(-1), sched, probe, [])
    trig, rate = None, None
    if len(stat):
        t, rate = DetectionCountTrigger.threshold_from_histogram(np.bincount(stat), max_false_trigger)
        trig = DetectionCountTrigger(threshold=t)
    fired = trigger_catches(c, sched, trig, bursts).tolist() if trig else []
    taus = [b.tau_rounds for b in bursts if b.tau_rounds]
    burst_cond = BurstConditions(tau_rounds=float(np.median(taus)) if taus else 30.0, q_phi=0.0)
    rep = None
    cfg = None
    if replay and bursts:
        cfg = replay if isinstance(replay, ReplayConfig) else ReplayConfig(distance=distance, hold=hold)
        burst_cond = replace(burst_cond, q_phi=cfg.q_phi)
        rep = _replay(bursts, fired, cfg, progress)
    reg = regime(distance, burst_cond, hold).report()
    reg = reg.replace(
        "[      ok] burst amplitude: 1 x plateau (studies used 1.0)",
        "[untested] burst amplitude: not comparable from counts (the replay matches your peak excess instead)",
    )
    return Assessment(
        len(c),
        q,
        bursts,
        trig,
        rate,
        fired,
        rep,
        reg,
        {"distance": distance, "hold": hold, "max_false_trigger": max_false_trigger, "z": z}
        | ({"replay": asdict(cfg)} if cfg else {}),
    )


def _replay(bursts: list[FoundBurst], fired: list[bool], cfg: ReplayConfig, progress=None) -> dict:
    usable = [(k, b) for k, b in enumerate(bursts) if b.tau_rounds][: cfg.max_bursts]
    if not usable:
        return {}
    rp = _Replay(cfg)
    normal, held, trig, per = [], [], [], []
    strengths: dict[float, float] = {}
    for n, (k, b) in enumerate(usable):
        key = round(b.peak_excess, 3)
        if key not in strengths:
            strengths[key] = rp.match_strength(b.peak_excess)
        seed = int.from_bytes(hashlib.sha256(f"{cfg.seed}:{k}".encode()).digest()[:4], "little")
        f = rp.failures(float(b.tau_rounds or 0.0), strengths[key], seed)
        normal.append(f["normal"])
        held.append(f["held"])
        hit = bool(fired[k]) if fired else False
        trig.append(f["held"] if hit else f["normal"])
        per.append(
            {"burst": k, "tau_rounds": b.tau_rounds, "scale": strengths[key], **f, "trigger_fired": hit}
        )
        if progress:
            progress(n + 1, len(usable))
    nn, hh, tt = (np.asarray(x, float) for x in (normal, held, trig))

    def block(num):
        return {
            "ratio": float(num.sum() / nn.sum()) if nn.sum() else None,
            "ratio_95pct": _ratio_ci(nn, num) if nn.sum() else [float("nan")] * 2,
            "held": int(num.sum()),
            "normal": int(nn.sum()),
        }

    return {
        "distance": cfg.distance,
        "hold": cfg.hold,
        "bursts": len(usable),
        "shots_per_basis": cfg.shots,
        "always": block(hh),
        "triggered": block(tt),
        "per_burst": per,
    }


def synthetic_counts(
    rounds: int = 200_000,
    detectors_per_round: int = 80,
    quiet_rate: float = 0.02,
    bursts: int = 12,
    tau_rounds: float = 30.0,
    peak_excess: float = 0.15,
    seed: int = 0,
) -> np.ndarray:
    """A synthetic counts timeline with exponentially decaying bursts, for trying the assessment out."""
    rng = np.random.default_rng(seed)
    p = np.full(rounds, quiet_rate)
    starts = np.sort(rng.choice(np.arange(500, rounds - 1000), size=bursts, replace=False))
    for s in starts:
        t = np.arange(rounds - s)
        p[s:] += peak_excess * np.exp(-t / tau_rounds) * rng.uniform(0.7, 1.3)
    return rng.binomial(detectors_per_round, np.clip(p, 0, 1))


def save(a: Assessment, out: str | Path) -> None:
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "hold_assessment.json").write_text(json.dumps(a.to_dict(), indent=1, default=float) + "\n")
    (o / "hold_assessment.md").write_text(a.report() + "\n")
