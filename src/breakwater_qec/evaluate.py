"""Would burst-aware decoding help this circuit? One call, no settings.

    import breakwater_qec as bw
    print(bw.evaluate("my_circuit.stim"))

or `breakwater evaluate my_circuit.stim`. It simulates bursts on the circuit, decodes the same shots with and
without burst awareness, and says what it found, including when nothing was gained or something was lost.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from .stim_burst import Burst

SLOW_ROW_SECONDS = 20.0


@dataclass
class Evaluation:
    """What `evaluate` measured. Print it, or read `rows`, `helped` and `decoder`."""

    rows: list[dict]
    decoder: str
    baseline: str
    helped: bool
    text: str

    def __str__(self) -> str:
        return self.text

    __repr__ = __str__


def _span(rows) -> str:
    lo, hi = min(r["shots"] for r in rows), max(r["shots"] for r in rows)
    return f"{lo:,}" if lo == hi else f"{lo:,} to {hi:,}"


def _scenarios(model) -> list[tuple[str, Burst]]:
    from .burst_decode import default_templates

    small, large = default_templates(model)[0], default_templates(model)[-1]
    r = model.rounds()
    strong = replace(small, length=1.4 * small.length, tau=max(2.0, r / 2), p_depol=0.1, through_round=0.0)
    return [
        ("strong, fades within a shot", strong),
        ("weaker, outlasts a shot", replace(large, tau=5.0 * r, p_depol=0.03, through_round=0.0)),
        ("strong, all through a round", replace(strong, through_round=1.0)),
    ]


def evaluate(
    source,
    preset=None,
    *,
    burst: Burst | None = None,
    decoder="auto",
    shots: int = 20_000,
    seed: int = 0,
    **preset_options,
) -> Evaluation:
    """Compare decoding with and without burst awareness on simulated bursts.

    Parameters
    ----------
    source : stim.Circuit or path to a .stim file
    preset, burst, **preset_options
        The burst to simulate, as for `add_bursts`. With neither, three generic bursts are simulated, and the
        decoder is not told what kind to expect.
    decoder
        As for `BurstAwareDecoder`; "auto" picks one that suits the code.
    shots : int
        Shots per row, spread over nine impact points. With the slow engines (Tesseract, BP+OSD)
        a row stops at 2,000 shots or after about 20 seconds.
    """
    from .drop_in import BurstAwareDecoder, _as_bursts, _is_dem, add_bursts, burst_model, load
    from .trial import _wilson, mcnemar

    circuit = load(source)
    if _is_dem(circuit):
        raise TypeError("evaluate simulates bursts on qubits, so it needs the circuit, not an error model")
    model = burst_model(circuit)
    named = preset is not None or burst is not None
    if named:
        (b,) = _as_bursts(circuit, preset, burst, None, None, preset_options)
        aware = BurstAwareDecoder(circuit, burst=b, decoder=decoder, seed=seed + 1)
        scenarios = [("the burst you named", b)]
    else:
        if preset_options:
            raise TypeError(f"options {sorted(preset_options)} describe a burst: give preset= or burst= too")
        aware = BurstAwareDecoder(circuit, decoder=decoder, seed=seed + 1)
        scenarios = _scenarios(model)
    if aware.engine != "matching":
        shots = min(shots, 2000)
    baseline = "PyMatching (correlated)" if aware.engine == "matching" else aware.engine

    xy = model.positions()
    lo, hi = xy.min(0), xy.max(0)
    points = [lo + (hi - lo) * (np.array([i, j]) + 0.5) / 3 for i in range(3) for j in range(3)]
    each = max(1, shots // len(points))
    rows = []

    def score(name, circuits):
        base, ours = [], []
        samplers = [c.compile_detector_sampler(seed=seed + 100 + i) for i, c in enumerate(circuits)]
        n = each if len(circuits) > 1 else each * len(points)
        chunk = n if aware.engine == "matching" else 1
        start = time.monotonic()
        for _ in range(0, n, chunk):
            for sampler in samplers:
                det, obs = sampler.sample(chunk, separate_observables=True)
                base.append((np.asarray(aware.quiet.decode_batch(det)) != obs).any(1))
                ours.append((aware.decode_batch(det) != obs).any(1))
            if time.monotonic() - start > SLOW_ROW_SECONDS:
                break
        x, y = np.concatenate(base), np.concatenate(ours)
        better, worse = int((x & ~y).sum()), int((y & ~x).sum())
        rows.append(
            {
                "burst": name,
                "shots": len(x),
                "baseline_failures": int(x.sum()),
                "breakwater_failures": int(y.sum()),
                "p_value": mcnemar(better, worse),
            }
        )

    for name, b in scenarios:
        score(name, [add_bursts(circuit, burst=replace(b, x=float(p[0]), y=float(p[1]))) for p in points])
    score("no burst", [circuit])

    out = [
        f"{'simulated burst':<29}{baseline:<26}{'Breakwater':<26}difference",
        "-" * 105,
    ]
    for r in rows:
        x, y, n = r["baseline_failures"], r["breakwater_failures"], r["shots"]
        if r["p_value"] >= 0.05:
            r["change"] = "not resolved"
        elif y < x:
            r["change"] = f"{x / y:.1f} times fewer failures" if y else "no failures left"
        else:
            r["change"] = f"{y / x:.1f} times MORE failures" if x else "MORE failures"
        cells = [f"{k / n:.2%} ({_wilson(k, n)[0]:.2%}-{_wilson(k, n)[1]:.2%})" for k in (x, y)]
        out.append(f"{r['burst']:<29}{cells[0]:<26}{cells[1]:<26}{r['change']}")
    during = rows[:-1]
    helped = any(r["p_value"] < 0.05 and r["breakwater_failures"] < r["baseline_failures"] for r in during)
    hurt = [r for r in rows if r["p_value"] < 0.05 and r["breakwater_failures"] > r["baseline_failures"]]
    if hurt:
        end = f"It made things worse for: {', '.join(r['burst'] for r in hurt)}. Name the kind of burst you expect."
    elif helped:
        end = "Burst-aware decoding helps this circuit when a burst like these hits."
    elif rows[0]["shots"] < 1000 or rows[len(during) - 1]["shots"] < 1000:
        end = (
            f"Too few shots to tell: {aware.engine} is slow under bursts. decoder='bposd' is quicker but less "
            "accurate."
        )
    else:
        end = "No gain could be resolved. Try more shots, or a circuit with more distance."
    how = "decoder = bw.BurstAwareDecoder(circuit)"
    if named:
        how = f"decoder = bw.BurstAwareDecoder(circuit, {'preset=' + repr(preset) if preset else 'burst=burst'})"
    out += [
        "",
        f"{end} (Failures per shot, {_span(rows)} shots per row, 95% intervals. Simulation only.)",
        "",
        "To use it:",
        "    import breakwater_qec as bw",
        f"    {how}",
        "    predictions = decoder.decode_batch(detection_events)",
    ]
    return Evaluation(rows, aware.engine, baseline, helped, "\n".join(out))
