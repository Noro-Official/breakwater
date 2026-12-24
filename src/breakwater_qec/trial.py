"""Does burst-aware decoding help on recorded data? One paired test, with a report that is safe to share.

Give it the circuit you ran, the detection events you recorded, and the logical flips that actually happened.
The first part of the shots (in time order) sets the evidence threshold, and the kind of burst if you ask for it
to be fitted. The rest is scored once, by three decoders on the same shots:

* PyMatching;
* PyMatching with correlations, the baseline to beat, because it knows nothing about bursts;
* Breakwater's burst-aware matching.

The main result is the paired comparison of the last two: shots only one of them got wrong, with an exact
McNemar test. The report holds counts and settings, never detection events or logical outcomes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .stim_burst import Burst

FORMAT = "breakwater.trial/1"
ALPHA = 0.05


@dataclass
class Trial:
    """A finished trial. `report()` is Markdown; `save(folder)` writes trial.json and trial.md."""

    data: dict

    @property
    def verdict(self) -> str:
        return self.data["verdict"]

    def save(self, folder: str | Path) -> Path:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        (out / "trial.json").write_text(json.dumps(self.data, indent=1, allow_nan=False) + "\n")
        (out / "trial.md").write_text(self.report() + "\n")
        return out

    def report(self) -> str:
        d, r = self.data, self.data["results"]
        n = d["shots"]["scored"]
        rows = [
            f"| {name} | {k} | {100 * k / n:.3g}% ({100 * lo:.2g}–{100 * hi:.2g}) |"
            for name, k in r["failures"].items()
            for lo, hi in [_wilson(k, n)]
        ]
        m = r["paired"]
        s = r["burst_shots"]
        lines = [
            "# Burst-aware decoding trial",
            "",
            f"**{d['verdict']}** {d['reason']}",
            "",
            f"| decoder | failures in {n:,} shots | rate (95% interval) |",
            "|---|---|---|",
            *rows,
            "",
            f"- Only correlated PyMatching failed: {m['only_baseline_failed']} shots. Only Breakwater failed: "
            f"{m['only_breakwater_failed']}. Exact McNemar p = {m['p_value']:.2g}.",
            f"- Breakwater used a burst model on {s['shots']:,} scored shots ({100 * s['shots'] / n:.2g}%), where "
            f"correlated PyMatching failed {s['baseline_failures']} times and Breakwater "
            f"{s['breakwater_failures']}. On all other shots the two are the same decoder.",
            f"- Burst model: {d['template_source']}"
            + (f": {_burst_line(d['template'])}." if d["template"] else "."),
            f"- The recorded background noise is {d['noise_factor']:.2f} times the model's (1 is a perfect match).",
            f"- Settings were fixed on the first {d['shots']['calibration']:,} shots and not on the scored ones.",
            f"- Circuit: {d['circuit']['detectors']} detectors, {d['circuit']['rounds']} rounds, "
            f"{d['circuit']['observables']} observables (sha256 {d['circuit']['sha256'][:12]}). Decoded with "
            f"{d['error_model']}. Breakwater {d['versions']['breakwater_qec']}, "
            f"PyMatching {d['versions']['pymatching']}.",
        ]
        if d["synthetic"]:
            lines.insert(
                2, "> **Synthetic data**, made to show what a report looks like. Not a measurement.\n"
            )
        return "\n".join(lines)


def _template(burst: Burst) -> dict:
    """The burst's settings without its position. An unlimited duration is null, since JSON has no infinity."""
    d = {k: v for k, v in asdict(burst).items() if k not in ("x", "y", "onset", "protected")}
    return {k: None if isinstance(v, float) and math.isinf(v) else v for k, v in d.items()}


def _burst_line(b: dict) -> str:
    return (
        f"decay {b['tau']:.3g} rounds, length {b['length']:.3g} coordinate units, p_depol {b['p_depol']:.3g}, "
        f"p_phase {b['p_phase']:.3g}, p_meas {b['p_meas']:.3g}"
    )


def _wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (mid - half if k else 0.0), mid + half


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b and c discordant pairs."""
    from scipy.stats import binom

    n = b + c
    return min(1.0, 2 * float(binom.cdf(min(b, c), n, 0.5))) if n else 1.0


def run(
    circuit,
    events,
    observables,
    *,
    preset=None,
    burst=None,
    error_model=None,
    calibration_fraction: float = 0.5,
    fit: bool = False,
    quiet_switch_rate: float | None = None,
    seed: int = 1,
    synthetic: bool = False,
    **preset_options,
) -> Trial:
    """Run the trial.

    Parameters
    ----------
    circuit : stim.Circuit
        The circuit that was run, with qubit coordinates, and noise close to the device's.
    events, observables : arrays of 0/1
        Recorded detection events (shots x detectors) and actual logical flips (shots x observables), in the
        order they were taken.
    preset, burst, **preset_options
        The kind of burst to expect, as for `BurstAwareMatching`. With neither, a range of bursts is
        searched for at once.
    fit : bool
        Fit the burst to the calibration shots instead, which needs bursts strong enough to find there.
    error_model : stim.DetectorErrorModel, optional
        Your own calibrated error model with detector coordinates, used by every decoder in place of the
        circuit's noise.
    calibration_fraction : float
        Share of the shots, taken first, that sets the burst model and threshold. They are never scored.
    quiet_switch_rate : float
        Target share of burst-free shots that may use a burst model (default 1 in 10,000).
    """
    from importlib.metadata import version

    from .drop_in import DEFAULT_SWITCH_RATE, BurstAwareMatching, _as_bursts, burst_matching, load

    circuit = load(circuit)
    det = np.asarray(events, bool)
    obs = np.asarray(observables, bool)
    if obs.ndim == 1:
        obs = obs[:, None]
    if det.ndim != 2 or det.shape[1] != circuit.num_detectors:
        raise ValueError(f"events must be shots x {circuit.num_detectors}, got {det.shape}")
    if obs.shape != (len(det), circuit.num_observables):
        raise ValueError(f"observables must be {(len(det), circuit.num_observables)}, got {obs.shape}")
    if not 0 < calibration_fraction < 1:
        raise ValueError("calibration_fraction must be between 0 and 1")
    cut = int(len(det) * calibration_fraction)
    if min(cut, len(det) - cut) < 100:
        raise ValueError("too few shots: at least 100 are needed on each side of the split")

    if quiet_switch_rate is None:
        quiet_switch_rate = DEFAULT_SWITCH_RATE
    if preset is None and burst is None:
        if preset_options:
            raise TypeError(f"options {sorted(preset_options)} need preset=")
        source = "none named, so a range of bursts was searched"
        if fit:
            burst, source = _fit(circuit, det[:cut]), "fitted to the calibration shots"
    elif fit:
        raise TypeError("fit=True finds the burst itself: leave out preset= and burst=")
    else:
        source = "named by the user" if preset is None else f"preset {preset}"
        # A preset is converted with the circuit's qubit spacing, which an error model does not carry.
        (burst,) = _as_bursts(circuit, preset, burst, None, None, preset_options)
    model = circuit if error_model is None else error_model
    aware = BurstAwareMatching(model, burst=burst, quiet_switch_rate=quiet_switch_rate, seed=seed)
    aware.decoder.threshold, factor = _threshold(aware.decoder, det[:cut], quiet_switch_rate, seed)

    test, truth = det[cut:], obs[cut:]
    wrong = {
        "PyMatching": _wrong(burst_matching(model, correlated=False), test, truth),
        "PyMatching, correlated": _wrong(aware.quiet, test, truth),
        "Breakwater": _wrong(aware, test, truth),
    }
    base, bw = wrong["PyMatching, correlated"], wrong["Breakwater"]
    assert aware.last_choice is not None
    switched = aware.last_choice >= 0
    b, c = int((base & ~bw).sum()), int((bw & ~base).sum())
    p = mcnemar(b, c)
    if p < ALPHA:
        verdict = "Burst-aware decoding helped." if b > c else "Burst-aware decoding hurt."
        reason = f"It changed the outcome of {b + c} scored shots, {b} for the better and {c} for the worse."
    else:
        verdict = "No resolved difference."
        reason = (
            f"The two decoders disagreed on {b + c} scored shots ({b} better, {c} worse), "
            "too few or too even to tell."
        )
    coords = circuit.get_detector_coordinates()
    times = {x[-1] for x in coords.values() if len(x)}
    return Trial(
        {
            "format": FORMAT,
            "verdict": verdict,
            "reason": reason,
            "synthetic": synthetic,
            "shots": {"calibration": cut, "scored": len(test)},
            "results": {
                "failures": {k: int(v.sum()) for k, v in wrong.items()},
                "paired": {"only_baseline_failed": b, "only_breakwater_failed": c, "p_value": p},
                "burst_shots": {
                    "shots": int(switched.sum()),
                    "baseline_failures": int((base & switched).sum()),
                    "breakwater_failures": int((bw & switched).sum()),
                },
            },
            "template": None if burst is None else _template(aware.template),
            "template_source": source,
            "quiet_switch_rate": quiet_switch_rate,
            "noise_factor": round(factor, 3),
            "error_model": "the circuit's noise model" if error_model is None else "a supplied error model",
            "circuit": {
                "sha256": hashlib.sha256(str(circuit).encode()).hexdigest(),
                "detectors": circuit.num_detectors,
                "observables": circuit.num_observables,
                "rounds": len(times),
            },
            "versions": {
                "breakwater_qec": __import__("breakwater_qec").__version__,
                **{k: version(k) for k in ("pymatching", "stim", "numpy")},
            },
        }
    )  # fmt: skip


def _threshold(decoder, calibration, quiet_switch_rate: float, seed: int) -> tuple[float, float]:
    """(threshold, noise factor): the evidence threshold for a device noisier or quieter than its model.

    Extra background noise looks like a burst to a threshold calibrated on the model alone. So the model's
    error probabilities are first multiplied by one factor, chosen so that simulated shots have as many
    detection events as the recorded ones, and the threshold is calibrated on that. Counts are averaged over
    the 80% of shots with the fewest events, which keeps occasional bursts from inflating the factor."""
    import stim

    from .burst_decode import alarm_threshold

    H = decoder.model.hyperedge_model(None).flattened()

    def sample(g: float, shots: int):
        dem = stim.DetectorErrorModel()
        for inst in H:
            if inst.type == "error":
                dem.append("error", min(0.5, g * inst.args_copy()[0]), inst.targets_copy())
            else:
                dem.append(inst)
        return dem.compile_sampler(seed=seed + 1).sample(shots)[0]

    def typical(det) -> float:
        n = np.sort(np.asarray(det).sum(1))
        return float(n[: max(1, int(0.8 * len(n)))].mean())

    target = typical(calibration)
    lo, hi = -5.0, 5.0  # log2 of the factor
    for _ in range(10):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if typical(sample(2**mid, 5000)) < target else (lo, mid)
    factor = 2 ** ((lo + hi) / 2)
    best = decoder.best(sample(factor, 20_000).astype(np.uint8))[1]
    return alarm_threshold(best, quiet_switch_rate), factor


def _wrong(decoder, det, obs) -> np.ndarray:
    return (np.asarray(decoder.decode_batch(det), bool) != obs).any(1)


def _fit(circuit, det):
    from .burst_fit import fit, to_burst

    summary = fit(circuit, [det])
    if not summary["events"]:
        raise ValueError(
            "no bursts were found in the calibration shots, so none can be fitted. Name the kind to test "
            'for, for example preset="willow_repetition_2024_fit", p_depol=0.05'
        )
    return to_burst(summary, circuit)


SYNTHETIC_BURST = Burst(x=5, y=5, length=2.5, tau=8.0, p_depol=0.2)  # for the made-up d = 5 data


def synthetic_data(shots: int = 60_000, burst_fraction: float = 0.1, seed: int = 0):
    """(circuit, events, observables) with bursts at random places in some shots, to try the trial on."""
    import stim

    from .stim_burst import add_burst

    c = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=5,
        rounds=15,
        after_clifford_depolarization=1e-3,
        before_measure_flip_probability=1e-3,
    )
    rng = np.random.default_rng(seed)
    det, obs = c.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    hit = np.nonzero(rng.random(shots) < burst_fraction)[0]
    for i, rows in enumerate(np.array_split(hit, 20)):
        x, y = rng.uniform(1, 9, 2)
        b = replace(SYNTHETIC_BURST, x=float(x), y=float(y), onset=float(rng.integers(0, 8)))
        s = add_burst(c, b).compile_detector_sampler(seed=seed + 1 + i)
        det[rows], obs[rows] = s.sample(len(rows), separate_observables=True)
    return c, det, obs
