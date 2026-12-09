"""Published measurements of impact bursts, and the range of each robustness-map axis they support.

Each `Measurement` records one number with its source. `AXIS_RANGES` translates them onto the regime axes of
the robustness map (report scale, duration cap, footprint), using PACER's own conventions: a 1 us QEC cycle
(configs/base.yaml cycle_time) and a 1.15 mm qubit pitch. `anchored_verdicts` then says, for each axis,
what the map concludes over the measured range only.

The translations are deliberately coarse and each states its reasoning; thresholds used by different
experiments to call a qubit "affected" are not identical, so footprint comparisons are order-of-magnitude.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

PACER_CYCLE_S = 1.0e-6
PACER_PITCH_MM = 1.15
PACER_NOMINAL_FOOTPRINT_SITES = (
    28  # median sites with dose >= 10% of the event's peak, count-sweep d = 9 bank
)
PROGRAM_ROUNDS = 45  # CNOT p1 schedule: 12 + 9 + 9 + 9 + 12 at d = 9 (order of magnitude)


@dataclass(frozen=True)
class Measurement:
    quantity: str
    value: str
    device: str
    source: str
    url: str


MEASUREMENTS = (
    Measurement(
        "burst decay time",
        "about 25 ms (fits cluster at 25-30 ms)",
        "Google Sycamore, not gap-engineered",
        "McEwen et al., Nature Physics 18, 107 (2022)",
        "https://arxiv.org/abs/2104.05219",
    ),
    Measurement(
        "burst rate",
        "about 1 per 10 s (Poisson)",
        "Google Sycamore, 26-qubit patch",
        "McEwen et al., Nature Physics 18, 107 (2022)",
        "https://arxiv.org/abs/2104.05219",
    ),
    Measurement(
        "burst extent",
        "initial hot spot about 10 mm^2, spreading to the whole 26-qubit patch; qubits about 1 mm apart",
        "Google Sycamore",
        "McEwen et al., Nature Physics 18, 107 (2022)",
        "https://arxiv.org/abs/2104.05219",
    ),
    Measurement(
        "T1 burst duration with strong gap engineering",
        "about 10 us; 35 +/- 15 us for large bursts",
        "Google gap-engineered array, 1.15 mm pitch",
        "Kurilovich et al., arXiv:2506.18228 (2025)",
        "https://arxiv.org/abs/2506.18228",
    ),
    Measurement(
        "correlated phase errors with strong gap engineering",
        "frequency shifts up to about 3 MHz (median peak 2 MHz) lasting about 1 ms",
        "Google gap-engineered array",
        "Kurilovich et al., arXiv:2506.18228 (2025)",
        "https://arxiv.org/abs/2506.18228",
    ),
    Measurement(
        "phase-burst extent and rate",
        "median 15 of 60 monitored qubits; about 1 per 71 s; more than half the qubits about once per 22 min",
        "Google gap-engineered array",
        "Kurilovich et al., arXiv:2506.18228 (2025)",
        "https://arxiv.org/abs/2506.18228",
    ),
    Measurement(
        "excitation (P1) burst duration",
        "5 us or less",
        "Google gap-engineered array",
        "Kurilovich et al., arXiv:2506.18228 (2025)",
        "https://arxiv.org/abs/2506.18228",
    ),
    Measurement(
        "gap engineering removes T1 degradation",
        "strongly gap-engineered qubits show no T1 degradation during impacts",
        "Google, both gap profiles on one substrate",
        "McEwen et al., PRL 133, 240601 (2024)",
        "https://arxiv.org/abs/2402.15644",
    ),
    Measurement(
        "cosmic-ray correlated-error rate",
        "1 per (592 +48/-41) s, 17.1 +/- 1.3% of all correlated events",
        "MIT Lincoln Laboratory, 10 transmons on a 5 x 5 mm chip",
        "Harrington et al., Nature Communications 16 (2025)",
        "https://arxiv.org/abs/2402.03208",
    ),
    Measurement(
        "muon-induced correlated-error rate",
        "about 0.40 per minute per cm^2",
        "IOP/Hefei qubit array",
        "Li et al., Nature Communications 16, 4677 (2025)",
        "https://arxiv.org/abs/2402.04245",
    ),
)


@dataclass(frozen=True)
class AxisRange:
    axis: str
    low: float | None  # None: not constrained by any measurement
    high: float | None
    reasoning: str


AXIS_RANGES = (
    AxisRange(
        "duration_cap",
        10.0,
        math.inf,
        "At PACER's 1 us cycle, the shortest measured bursts that matter for QEC (strongly gap-engineered T1 "
        "dips, about 10-35 us) last 10-35 rounds; correlated phase errors (about 1 ms) and bursts on "
        "non-gap-engineered devices (about 25 ms) outlast a 45-round program, i.e. are uncapped. Only P1 "
        "excitation bursts (5 us or less) are as short as 5 rounds.",
    ),
    AxisRange(
        "footprint",
        0.5,
        2.0,
        "PACER's nominal burst puts at least 10% of peak dose on about 28 sites. Measured bursts affect a median "
        "15 of 60 qubits at the same 1.15 mm pitch and up to the whole array; with different thresholds for "
        "'affected', this brackets the nominal footprint from about half to at least twice.",
    ),
    AxisRange(
        "report_scale",
        None,
        None,
        "No measurement separates readout-report errors during a burst from qubit errors; the axis stays "
        "unconstrained.",
    ),
)

MISSING_MECHANISMS = (
    "Correlated phase errors (impact-induced frequency shifts, about 2 MHz for about 1 ms over a median 15 of 60 "
    "qubits) persist on strongly gap-engineered qubits (Kurilovich et al. 2025). PACER's protection is a stronger "
    "gap, which removes QP-tunnelling T1 errors but, on this evidence, not phase errors; PACER's burst model does "
    "not include them. The open model can (noise.Burst.p_phase, applied regardless of protection).",
)


def anchored_verdicts(map_json: dict) -> list[dict]:
    """For each deployable comparison and regime axis: the cells inside the measured range and what they say."""
    rng = {r.axis: r for r in AXIS_RANGES}
    out = []
    for row in map_json["map"]:
        if row["axis"] not in rng or not row["deployable"] or row["comparator"] == "universal":
            continue
        r = rng[row["axis"]]
        cells = []
        for c in row["cells"]:
            v = math.inf if c["value"] is None else float(c["value"])
            inside = r.low is None or (r.low <= v <= (r.high if r.high is not None else math.inf))
            if inside:
                cells.append(c)
        signs = {c["sign_simultaneous"] for c in cells}
        if r.low is None:
            verdict = "axis not constrained by measurement"
        elif not cells:
            verdict = "no map cell inside the measured range"
        elif signs == {1}:
            verdict = "typed lower throughout the measured range"
        elif -1 in signs and 1 in signs:
            verdict = "sign changes inside the measured range"
        elif -1 in signs:
            verdict = "comparator lower somewhere in the measured range"
        elif 1 in signs:
            verdict = "typed lower where resolved in the measured range"
        else:
            verdict = "unresolved throughout the measured range"
        out.append(
            {
                "axis": row["axis"],
                "comparator": row["comparator"],
                "decoder": row["decoder"],
                "measured_range": [r.low, r.high],
                "cells_in_range": [c["value"] for c in cells],
                "full_axis_verdict": row["verdict_simultaneous"],
                "anchored_verdict": verdict,
            }
        )
    return out


def markdown(map_json: dict) -> str:
    lines = [
        "# Robustness map anchored to published measurements",
        "",
        "Generated by `breakwater anchor`. Sources are listed with every number; the translation onto the map's",
        f"axes uses PACER's 1 us cycle and {PACER_PITCH_MM} mm pitch.",
        "",
        "## Measurements",
        "",
        "| quantity | value | device | source |",
        "|---|---|---|---|",
    ]
    for m in MEASUREMENTS:
        lines.append(f"| {m.quantity} | {m.value} | {m.device} | [{m.source}]({m.url}) |")
    lines += [
        "",
        "## Measured range of each axis",
        "",
        "| axis | measured range | reasoning |",
        "|---|---|---|",
    ]
    for r in AXIS_RANGES:
        span = (
            "not constrained"
            if r.low is None
            else f"{r.low:g} to {'uncapped' if r.high == math.inf else f'{r.high:g}'}"
        )
        lines.append(f"| {r.axis} | {span} | {r.reasoning} |")
    lines += [
        "",
        "## What the map says inside the measured ranges",
        "",
        "| axis | comparator vs typed | decoder | cells in range | whole axis | measured range only |",
        "|---|---|---|---|---|---|",
    ]
    for v in anchored_verdicts(map_json):
        cells = ", ".join("uncapped" if c is None else f"{c:g}" for c in v["cells_in_range"]) or "none"
        lines.append(
            f"| {v['axis']} | {v['comparator']} | {v['decoder']} | {cells} | {v['full_axis_verdict']} | {v['anchored_verdict']} |"
        )
    lines += (
        ["", "## Mechanism the PACER model leaves out", ""]
        + [f"- {m}" for m in MISSING_MECHANISMS]
        + [
            "",
            "The five-round cell (Fig. 5c), whose reversal did not replicate, corresponds only to bursts as short as",
            "excitation bursts; the measured bursts that matter for QEC are longer.",
            "",
        ]
    )
    return "\n".join(lines)
