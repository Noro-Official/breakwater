"""Which conclusions survive a change of simulator: the open model against PACER, quantity by quantity.

Each row pairs one open-model configuration with the PACER result it most closely corresponds to, and one
comparison (layout and decoder). PACER values come from the robustness map (and the M3 result for the
three-patch parity measurement); open-model values from the open-model study summary. Both are excess-risk
differences, comparator minus typed, with 95% intervals.

A row's verdict:

- agree: both intervals exclude zero, same sign;
- same direction, one unresolved: one interval excludes zero, the other contains zero but has the same
  point sign;
- unresolved in both: both intervals contain zero;
- opposite point, one unresolved: one interval excludes zero, the other contains zero and its point
  estimate has the opposite sign (a warning, not a contradiction);
- disagree: both intervals exclude zero, with opposite signs.

Magnitudes are not compared. The two models differ in distance (the open study runs at d = 5 and 7, PACER at
9 and 13), burst parameterisation and circuit details, so only the direction of each effect is a fair test.
The pairing table states every correspondence and why it is approximate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Pair:
    config: str
    pacer: tuple[str, float] | str  # (map axis, axis value), or "m3"
    why: str


PAIRS = (
    Pair("cnot_d5_central", ("footprint", 1.0), "central burst against PACER's nominal cell (d = 9)"),
    Pair(
        "cnot_d7_central",
        ("distance", 9.0),
        "the nearest distance both models cover (open d = 7, PACER d = 9)",
    ),
    Pair("cnot_d5_short_footprint", ("footprint", 0.7), "half the central footprint against PACER's 0.7x"),
    Pair("cnot_d5_long_footprint", ("footprint", 2.0), "twice the central footprint against PACER's 2x"),
    Pair("cnot_d5_no_reports", ("report_scale", 0.0), "no report errors in either model"),
    Pair("cnot_d5_short_burst", ("duration_cap", 10.0), "a burst cut at 10 rounds in both"),
    Pair(
        "parity3_d5_central",
        "m3",
        "three-patch parity measurement against PACER's three-patch chain (M3, d = 9)",
    ),
)
UNPAIRED = {
    "cnot_d5_report_only": "PACER has no report-only burst",
    "cnot_d5_long_burst": "PACER varies the cap on duration, not the decay time",
    "cnot_d5_phase_errors": "PACER's model has no correlated phase errors",
    "cnot_d5_phase_only": "PACER's model has no correlated phase errors",
}
# (label, open comparison, decoder, PACER comparator, sign): sign converts the open row to comparator - typed
COMPARISONS = (
    ("shallow vs typed, D0", "shallow - typed", "D0", "shallow", 1),
    ("shallow vs typed, F (oracle)", "shallow - typed", "F", "shallow", 1),
    ("universal vs typed, D0", "typed - universal", "D0", "universal", -1),
)


def _state(diff: float, ci: tuple[float, float]) -> tuple[int, int]:
    """(resolved sign or 0, point sign)."""
    lo, hi = ci
    res = 1 if lo > 0 else -1 if hi < 0 else 0
    return res, (1 if diff > 0 else -1 if diff < 0 else 0)


def verdict(a: tuple[float, tuple[float, float]], b: tuple[float, tuple[float, float]]) -> str:
    (ra, pa), (rb, pb) = _state(*a), _state(*b)
    if ra and rb:
        return "agree" if ra == rb else "disagree"
    if ra or rb:
        r, p = (ra, pb) if ra else (rb, pa)
        return "same direction, one unresolved" if r == p else "opposite point, one unresolved"
    return "unresolved in both"


def _pacer_cell(map_json: dict, axis: str, value: float, comparator: str, decoder: str) -> dict | None:
    for row in map_json["map"]:
        if row["axis"] == axis and row["comparator"] == comparator and row["decoder"] == decoder:
            for c in row["cells"]:
                if c["value"] is not None and abs(float(c["value"]) - value) < 1e-9:
                    return c
    return None


def _open_row(summary: dict, config: str, comparison: str, decoder: str) -> dict | None:
    for r in summary.get(config, {}).get("comparisons", []):
        if r["comparison"] == comparison and r["decoder"] == decoder:
            return r
    return None


def _m3_row(m3: dict | None, comparison: str, decoder: str) -> dict | None:
    if not m3:
        return None
    for r in m3.get("comparisons", []):
        if r.get("comparison") == comparison and r.get("decoder") == decoder:
            return r
    return None


def compare(summary: dict, map_json: dict, m3_result: dict | None = None) -> list[dict]:
    rows = []
    for p in PAIRS:
        for label, ocomp, dec, pcomp, sign in COMPARISONS:
            o = _open_row(summary, p.config, ocomp, dec)
            if isinstance(p.pacer, str):
                m = _m3_row(m3_result, f"{pcomp} - typed", dec) if pcomp == "shallow" else None
                pv = None if m is None else (m["diff"], tuple(m["diff_ci95"]))
                src = "M3 result" if m3_result else "M3 pending"
            else:
                axis, value = p.pacer
                c = _pacer_cell(map_json, axis, value, pcomp, dec)
                pv = None if c is None else (c["diff"], tuple(c["diff_ci_nominal"]))
                src = f"map {axis} = {value:g}"
            ov = (
                None
                if o is None
                else (sign * o["diff"], tuple(sorted((sign * o["diff_ci95"][0], sign * o["diff_ci95"][1]))))
            )
            rows.append(
                {
                    "config": p.config,
                    "comparison": label,
                    "pacer_source": src,
                    "pairing": p.why,
                    "open": ov,
                    "pacer": pv,
                    "verdict": verdict(ov, pv)
                    if ov and pv
                    else ("open pending" if pv else "no PACER value" if ov else "both pending"),
                }
            )
    return rows


def _fmt(v) -> str:
    if v is None:
        return "–"
    d, (lo, hi) = v
    return f"{d * 1e3:+.2f} ({lo * 1e3:+.2f} to {hi * 1e3:+.2f})"


# The stored open-model runs behind this page sampled the CNOT before PR #19. Drop this once they are rerun.
PREDATES_FIX = [
    "> **The open-model CNOT column predates a fix.** These runs used an open-model CNOT with a detector bug",
    "> (fixed in PR #19) that added false burst-free failures under matching. The `cnot_*` rows need a rerun",
    "> with the `open-model` workflow before their size or direction is relied on. PACER's values are unaffected.",
    "",
]


def markdown(rows: list[dict]) -> str:
    lines = [
        "# Open model against PACER",
        "",
        "Excess-risk difference, comparator minus typed, in units of 10⁻³ per operation, with 95% intervals.",
        "Positive means typed is lower. Only the direction is compared; see `model_comparison.py` for why.",
        "",
        *PREDATES_FIX,
        "| configuration | comparison | open model | PACER | PACER source | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['config']} | {r['comparison']} | {_fmt(r['open'])} | {_fmt(r['pacer'])} | "
            f"{r['pacer_source']} | {r['verdict']} |"
        )
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    lines += [
        "",
        "Verdicts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".",
        "",
        "## Pairings",
        "",
        "| configuration | PACER counterpart | why it is approximate |",
        "|---|---|---|",
    ]
    for p in PAIRS:
        tgt = "M3 (three-patch chain)" if isinstance(p.pacer, str) else f"{p.pacer[0]} = {p.pacer[1]:g}"
        lines.append(f"| {p.config} | {tgt} | {p.why} |")
    lines += [
        "",
        "Configurations without a PACER counterpart: "
        + "; ".join(f"{k} ({v})" for k, v in UNPAIRED.items())
        + ".",
        "",
    ]
    return "\n".join(lines)


def from_files(summary: Path, map_file: Path, m3_result: Path | None = None) -> list[dict]:
    m3 = json.loads(m3_result.read_text()) if m3_result and m3_result.exists() else None
    return compare(json.loads(summary.read_text()), json.loads(map_file.read_text()), m3)
