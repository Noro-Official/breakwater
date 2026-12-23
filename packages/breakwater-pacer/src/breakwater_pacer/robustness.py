"""Robustness map: does the typed layout's advantage hold across the physical models PACER has varied?

For every varied axis (a physical parameter of the burst model, code distance, or protection budget), the
map reports three things separately, because they answer different questions:

1. Monte Carlo uncertainty under each frozen model: the event-paired contrast with two intervals. The
   nominal interval is per contrast. The simultaneous interval holds jointly for every contrast in the
   map (studentized max-|t| over aligned bootstrap replicates), so a pattern read off the whole map is
   protected against multiple comparisons. A narrow interval here says nothing about physics.
2. Variation across the admissible model set: whether the sign of the contrast holds for every value of
   the axis that is declared admissible. Only then is the comparison labelled robust along that axis.
   Where the resolved sign changes between adjacent values of an ordered axis, the bracketing values are
   reported as a frontier.
3. Consistency with observations: whether experimental data rule any of those models in or out. No
   observational constraint is available yet, so this is reported as `not assessed`, never assumed.

By default replicates include within-event binomial resampling, which is correct for layout contrasts:
the measured shot-level coupling between layouts is nil (see `coupling.py`).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from breakwater_pacer.archive import load_cohort
from breakwater_pacer.golden import EQUIVALENCE_MARGIN, PRECISION_DECODERS
from breakwater_qec.bootstrap import StratifiedEventBootstrap
from breakwater_qec.estimands import Contrast, QuietBaseline, Status, contrast

TYPED = "typed_paper"
OBSERVATIONS_NOT_ASSESSED = "not assessed: no observational constraint on these parameters is available yet"
LEVEL = 0.95


@dataclass(frozen=True)
class Axis:
    """A varied model parameter: its ordered values, and the regime arm prefix that realises each."""

    name: str
    unit: str
    values: tuple[float, ...]  # ordered; math.inf means "uncapped" where relevant
    prefixes: tuple[str, ...]  # arm prefix in the regime cohort for each value
    nominal: float


# The regime cohort (Fig. 5b,c): d = 9, 600 impacts, decoders D0 and F. Value 1 / uncapped is `rs1`.
REGIME_AXES = (
    Axis(
        "report_scale",
        "x nominal report-flip probability",
        (0.0, 0.25, 0.5, 1.0, 2.0),
        ("rs0", "rs0.25", "rs0.5", "rs1", "rs2"),
        1.0,
    ),
    Axis(
        "duration_cap",
        "rounds after onset",
        (2.0, 5.0, 10.0, 20.0, math.inf),
        ("dur2", "dur5", "dur10", "dur20", "rs1"),
        math.inf,
    ),
    Axis(
        "footprint", "x nominal impact footprint", (0.7, 1.0, 1.4, 2.0), ("fp0.7", "rs1", "fp1.4", "fp2"), 1.0
    ),
)
REGIME_COMPARATORS = ("shallow", "deep", "memory", "priority", "universal")
# Every comparator except `universal` relocates the same weak-site budget as typed (p1core masks at the same
# weak fraction), so those contrasts compare placements at matched cost. `universal` protects every ancilla:
# a reference ceiling, not an alternative placement.
NOT_BUDGET_MATCHED = {"universal": "all ancillas protected (reference ceiling, not budget-matched)"}


@dataclass
class Cell:
    """One frozen model: the comparator-minus-typed contrast at one value of one axis."""

    axis: str
    value: float
    comparator: str
    contrast: Contrast
    simultaneous_ci: list[float] | None = None

    @property
    def sign(self) -> int:
        """Nominal: +1 typed resolved lower, -1 comparator resolved lower, 0 unresolved or equivalent."""
        return {Status.B_LOWER: 1, Status.A_LOWER: -1}.get(self.contrast.status, 0)

    @property
    def sign_simultaneous(self) -> int:
        """The same, under the map-wide simultaneous interval."""
        lo, hi = self.simultaneous_ci or (-math.inf, math.inf)
        return 1 if lo > 0 else (-1 if hi < 0 else 0)


@dataclass
class AxisVerdict:
    """Robustness of one comparison (comparator vs typed, one decoder) along one axis."""

    axis: str
    comparator: str
    typed: str
    decoder: str
    deployable: bool
    cells: list[Cell]
    admissible: tuple[float, ...]
    note: str = ""
    observations: str = OBSERVATIONS_NOT_ASSESSED

    @property
    def budget_matched(self) -> bool:
        return self.comparator not in NOT_BUDGET_MATCHED

    def verdict(self, simultaneous: bool = True) -> tuple[str, list[tuple[float, float]]]:
        return judge(self.cells, self.admissible, simultaneous=simultaneous)


def judge(
    cells: list[Cell], admissible: tuple[float, ...] | None = None, simultaneous: bool = False
) -> tuple[str, list[tuple[float, float]]]:
    """Verdict across the admissible values and the frontiers where a resolved sign flips.

    Verdicts:
        `typed robustly lower`: typed resolved lower at every admissible value;
        `comparator robustly lower`: the reverse;
        `sign changes`: both directions are resolved somewhere in the admissible set;
        `typed lower where resolved` / `comparator lower where resolved`: one direction resolved, the
            rest unresolved, so robustness is not established;
        `unresolved everywhere`.
    """
    cells = sorted(cells, key=lambda c: c.value)
    admitted = [c for c in cells if admissible is None or c.value in admissible]
    signs = [c.sign_simultaneous if simultaneous else c.sign for c in admitted]
    if signs and all(s == 1 for s in signs):
        verdict = "typed robustly lower"
    elif signs and all(s == -1 for s in signs):
        verdict = "comparator robustly lower"
    elif 1 in signs and -1 in signs:
        verdict = "sign changes"
    elif 1 in signs:
        verdict = "typed lower where resolved"
    elif -1 in signs:
        verdict = "comparator lower where resolved"
    else:
        verdict = "unresolved everywhere"
    resolved = [(c, s) for c, s in zip(admitted, signs) if s != 0]
    frontiers = [(a.value, b.value) for (a, sa), (b, sb) in zip(resolved, resolved[1:]) if sa != sb]
    return verdict, frontiers


def attach_simultaneous(verdicts: list[AxisVerdict], level: float = LEVEL) -> float:
    """Map-wide simultaneous intervals by the studentized max-|t| over aligned bootstrap replicates.

    Within a cohort, replicates share their resampled events, so their dependence is kept. Cohorts are
    resampled independently, so aligning them by replicate index is a valid joint draw. Returns the
    critical value c; each cell's simultaneous interval is diff +/- c * se.
    """
    cells = [c for v in verdicts for c in v.cells]
    if any(c.contrast.diff_replicates is None for c in cells):
        raise ValueError("simultaneous intervals need every cell's bootstrap replicates")
    stats = [
        (np.asarray(c.contrast.diff_replicates), float(np.std(np.asarray(c.contrast.diff_replicates))))
        for c in cells
    ]
    n = min(len(r) for r, _ in stats)
    z = np.zeros(n)
    for c, (reps, se) in zip(cells, stats):
        if se > 0:
            z = np.maximum(z, np.abs(reps[:n] - c.contrast.diff) / se)
    crit = float(np.quantile(z, level))
    for c, (_, se) in zip(cells, stats):
        c.simultaneous_ci = [c.contrast.diff - crit * se, c.contrast.diff + crit * se]
    return crit


# ------------------------------------------------------------------------------------------- sources
def regime_map(
    archive: Path,
    decoders=("D0", "F"),
    within_event: str = "binomial",
    admissible: dict[str, tuple[float, ...]] | None = None,
) -> list[AxisVerdict]:
    """Typed against each placement along report scale, duration cap and footprint (d = 9)."""
    cohort = load_cohort(archive, "regime")
    boot = StratifiedEventBootstrap(cohort.bank)
    baseline = QuietBaseline.from_pacer_json(archive / "quiet_d9.json", 9, decoders)
    out = []
    for axis in REGIME_AXES:
        for comp in REGIME_COMPARATORS:
            for dec in decoders:
                cells = [
                    Cell(
                        axis.name,
                        value,
                        comp,
                        contrast(
                            cohort.table,
                            boot,
                            f"{prefix}|{comp}",
                            f"{prefix}|{TYPED}",
                            dec,
                            baseline,
                            baseline_draws=False,
                            within_event=within_event,
                        ),
                    )
                    for value, prefix in zip(axis.values, axis.prefixes)
                ]
                adm = (admissible or {}).get(axis.name) or axis.values
                out.append(AxisVerdict(axis.name, comp, TYPED, dec, cells[0].contrast.deployable, cells, adm))
    return out


def distance_map(archive: Path, within_event: str = "binomial") -> list[AxisVerdict]:
    """Typed against shallow and deep at d = 9 and d = 13 (precision cohorts), every decoder."""
    by_d = {}
    for name in ("precision_d9", "precision_d13"):
        cohort = load_cohort(archive, name)
        d = cohort.d
        boot = StratifiedEventBootstrap(cohort.bank)
        baseline = QuietBaseline.from_pacer_json(
            archive / f"quiet_d{d}_p2.json", cohort.tm(TYPED), PRECISION_DECODERS, jeffreys_seed=20261030 + d
        )
        by_d[d] = (cohort, boot, baseline)
    out = []
    for comp in ("shallow", "deep"):
        for dec in PRECISION_DECODERS:
            cells = [
                Cell(
                    "distance",
                    float(d),
                    comp,
                    contrast(
                        cohort.table,
                        boot,
                        comp,
                        TYPED,
                        dec,
                        baseline,
                        margin=EQUIVALENCE_MARGIN[d],
                        within_event=within_event,
                    ),
                )
                for d, (cohort, boot, baseline) in by_d.items()
            ]
            out.append(
                AxisVerdict(
                    "distance",
                    comp,
                    TYPED,
                    dec,
                    cells[0].contrast.deployable,
                    cells,
                    tuple(float(d) for d in by_d),
                )
            )
    return out


def count_map(count_sweep_dir: Path, within_event: str = "binomial") -> list[AxisVerdict]:
    """Typed with n protected ancillas against shallow with 168 (count sweep, d = 9, D0C)."""
    from breakwater_pacer.golden import COUNT_SWEEP_REFERENCE, COUNT_SWEEP_SEED, count_sweep_result
    from breakwater_qec.events import EventBank
    from breakwater_qec.records import TaskTable

    stored = json.loads((count_sweep_dir / "RESULTS.json").read_text())
    study = json.loads((count_sweep_dir / "study.json").read_text())
    bank = EventBank.from_npz(count_sweep_dir / study["events_file"])
    table = TaskTable.from_count_csv(count_sweep_dir / "per_event_counts.csv.gz", bank.n, "D0C")
    boot = StratifiedEventBootstrap(bank, seed=COUNT_SWEEP_SEED)
    baseline = QuietBaseline.from_pacer_json(
        count_sweep_dir / "quiet_d9.json", 9, ("D0", "D0C"), jeffreys_seed=COUNT_SWEEP_SEED + 1
    )
    ref_arm, ref_count = COUNT_SWEEP_REFERENCE
    counts = [int(n) for n in stored["protected_counts"]]
    cells = [
        Cell(
            "protected_count",
            float(n),
            f"shallow ({ref_count})",
            contrast(table, boot, ref_arm, f"n{n}|typed", "D0C", baseline, within_event=within_event),
        )
        for n in counts
    ]
    m, _ = count_sweep_result(count_sweep_dir)
    note = (
        f"typed matches shallow-{ref_count} at {m.n_star:.1f} ({m.n_star_ci[0]:.1f}-{m.n_star_ci[1]:.1f}) "
        f"protected ancillas; {100 * m.lower_edge_fraction:.0f}% of replicates sit at the lowest swept count"
    )
    return [
        AxisVerdict(
            "protected_count",
            f"shallow ({ref_count})",
            "typed (n)",
            "D0C",
            True,
            cells,
            tuple(float(n) for n in counts),
            note=note,
        )
    ]


def population_map(export: Path, within_event: str = "binomial") -> list[AxisVerdict]:
    """Deep against typed_K7 at d = 13 (population study, 1,200 impacts), background and oracle decoding."""
    from breakwater_pacer.golden import POPULATION_SEED
    from breakwater_qec.events import EventBank
    from breakwater_qec.records import TaskTable

    bank = EventBank.from_npz(export / "event_bank_98501_weights.npz")
    table = TaskTable.from_population_export(export, bank.n)
    boot = StratifiedEventBootstrap(bank, seed=POPULATION_SEED)
    q = json.loads((export / "quiet_baseline_d13.json").read_text())["quiet_d13_TM13_D0C"]
    baseline = QuietBaseline.shared(
        {m: (q[m]["fail"], q[m]["shots"]) for m in ("Z", "X")},
        ("D0C", "FC_comp"),
        jeffreys_seed=POPULATION_SEED + 1,
    )
    out = []
    for dec in ("D0C", "FC_comp"):
        cells = [
            Cell(
                "d13_population",
                13.0,
                "deep",
                contrast(table, boot, "deep", "typed_K7", dec, baseline, within_event=within_event),
            )
        ]
        out.append(
            AxisVerdict(
                "d13_population",
                "deep",
                "typed_K7",
                dec,
                cells[0].contrast.deployable,
                cells,
                (13.0,),
                note="research-branch data; typed_K7 is the population study's typed variant",
            )
        )
    return out


# --------------------------------------------------------------------- layout x decoder information
@dataclass
class Interaction:
    """Does decoder information change the layout gap? I = (comparator - typed)_oracle - (comparator - typed)_background."""

    cohort: str
    comparator: str
    typed: str
    background: str
    oracle: str
    gap_background: list[float]  # point, ci low, ci high (comparator - typed excess risk)
    gap_oracle: list[float]
    interaction: list[float]

    @property
    def status(self) -> str:
        lo, hi = self.interaction[1], self.interaction[2]
        if hi < 0:
            return "information narrows the gap"
        if lo > 0:
            return "information widens the gap"
        return "unresolved"


def _interaction(table, boot, baseline, cohort, comp, typed, bg, orc, within_event) -> Interaction:
    from breakwater_qec.estimands import excess_effect

    g_bg = excess_effect(
        table, boot, baseline, "", [(1.0, comp, bg), (-1.0, typed, bg)], within_event=within_event
    )
    g_or = excess_effect(
        table, boot, baseline, "", [(1.0, comp, orc), (-1.0, typed, orc)], within_event=within_event
    )
    inter = excess_effect(
        table,
        boot,
        baseline,
        "",
        [(1.0, comp, orc), (-1.0, typed, orc), (-1.0, comp, bg), (1.0, typed, bg)],
        within_event=within_event,
    )
    pack = lambda e: [e.point, *e.ci95]  # noqa: E731
    return Interaction(cohort, comp, typed, bg, orc, pack(g_bg), pack(g_or), pack(inter))


def information_interactions(
    archive: Path, population_export: Path | None = None, within_event: str = "binomial"
) -> list[Interaction]:
    """Layout x decoder-information interaction on every cohort that decodes the same events both ways.

    The two decoders of a pair read the same sampled shots, which positively couples them; independent
    within-event resampling therefore errs wide here. The archived-method interval (`within_event="none"`)
    errs narrow. Both bracket the truth.
    """
    out = []
    for name in ("precision_d9", "precision_d13"):
        cohort = load_cohort(archive, name)
        d = cohort.d
        boot = StratifiedEventBootstrap(cohort.bank)
        baseline = QuietBaseline.from_pacer_json(
            archive / f"quiet_d{d}_p2.json", cohort.tm(TYPED), PRECISION_DECODERS, jeffreys_seed=20261030 + d
        )
        for comp in ("shallow", "deep"):
            for bg, orc in (("D0", "F"), ("D0C", "FC")):
                out.append(
                    _interaction(
                        cohort.table, boot, baseline, f"d={d} precision", comp, TYPED, bg, orc, within_event
                    )
                )
    cohort = load_cohort(archive, "regime")
    boot = StratifiedEventBootstrap(cohort.bank)
    baseline = QuietBaseline.from_pacer_json(archive / "quiet_d9.json", 9, ("D0", "F"))
    for comp in ("shallow", "deep", "memory", "priority"):
        out.append(
            _interaction(
                cohort.table,
                boot,
                baseline,
                "d=9 regime (nominal model)",
                f"rs1|{comp}",
                f"rs1|{TYPED}",
                "D0",
                "F",
                within_event,
            )
        )
    if population_export is not None:
        import json as _json

        from breakwater_pacer.golden import POPULATION_SEED
        from breakwater_qec.events import EventBank
        from breakwater_qec.records import TaskTable

        bank = EventBank.from_npz(population_export / "event_bank_98501_weights.npz")
        table = TaskTable.from_population_export(population_export, bank.n)
        boot = StratifiedEventBootstrap(bank, seed=POPULATION_SEED)
        q = _json.loads((population_export / "quiet_baseline_d13.json").read_text())["quiet_d13_TM13_D0C"]
        baseline = QuietBaseline.shared(
            {m: (q[m]["fail"], q[m]["shots"]) for m in ("Z", "X")},
            ("D0C", "FC_comp"),
            jeffreys_seed=POPULATION_SEED + 1,
        )
        out.append(
            _interaction(
                table, boot, baseline, "d=13 population", "deep", "typed_K7", "D0C", "FC_comp", within_event
            )
        )
    return out


def information_markdown(rows: list[Interaction]) -> str:
    lines = [
        "## Layout x decoder information",
        "",
        "Does giving the decoder the realised event (oracle) change the gap between a placement and typed? "
        "Gaps are comparator minus typed excess risk; the interaction is the oracle gap minus the "
        "background gap. Nominal 95% intervals; the two decoders read the same shots, so independent "
        "within-event resampling errs wide here.",
        "",
        "| cohort | comparator | decoders | gap, background | gap, oracle | interaction | reading |",
        "|---|---|---|---|---|---|---|",
    ]
    f = lambda v: f"{v[0]:.2e} ({v[1]:.2e}, {v[2]:.2e})"  # noqa: E731
    for r in rows:
        comp = r.comparator.split("|")[-1]
        lines.append(
            f"| {r.cohort} | {comp} | {r.background} → {r.oracle} | {f(r.gap_background)} | "
            f"{f(r.gap_oracle)} | {f(r.interaction)} | {r.status} |"
        )
    return "\n".join(lines) + "\n"


def confirmatory_markdown(results_dir: Path) -> str:
    """Pre-registered confirmatory results recorded in docs/results, outside the map's simultaneous family."""
    files = sorted(results_dir.glob("*_confirmatory_result.json"))
    if not files:
        return ""
    lines = [
        "## Confirmatory studies",
        "",
        "Frozen protocols run on fresh events; reported separately from the simultaneous family above.",
        "",
        "| study | comparison | decoder | ratio (95%) | decision |",
        "|---|---|---|---|---|",
    ]
    for f in files:
        r = json.loads(f.read_text())
        for c in r["comparisons"]:
            ratio = (
                "—"
                if c["ratio"] is None
                else f"{c['ratio']:.2f} ({c['ratio_ci95'][0]:.2f}-{c['ratio_ci95'][1]:.2f})"
            )
            dec = c["decoder"] + ("" if c["deployable"] else " (oracle)")
            decision = r["decision"] if c["primary"] else "secondary"
            lines.append(
                f"| {r['protocol']} ({r['n_events']} events) | {c['comparison']} | {dec} | {ratio} | {decision} |"
            )
    return "\n".join(lines) + "\n"


def build(
    archive: Path,
    population_export: Path | None = None,
    within_event: str = "binomial",
    admissible: dict[str, tuple[float, ...]] | None = None,
) -> tuple[list[AxisVerdict], float]:
    """The full map and its simultaneous critical value."""
    verdicts = distance_map(archive, within_event) + regime_map(
        archive, within_event=within_event, admissible=admissible
    )
    count_dir = archive.parent / "count_sweep"
    if (count_dir / "RESULTS.json").is_file():
        verdicts += count_map(count_dir, within_event)
    if population_export is not None:
        verdicts += population_map(population_export, within_event)
    crit = attach_simultaneous(verdicts)
    return verdicts, crit


# ------------------------------------------------------------------------------------------- rendering
def _fmt_value(axis: str, v: float) -> str:
    if math.isinf(v):
        return "uncapped"
    if axis in ("distance", "d13_population"):
        return f"d={int(v)}"
    return f"{int(v)}" if axis == "protected_count" else f"{v:g}"


def _fmt_cell(c: Cell) -> str:
    k = c.contrast
    if c.sign_simultaneous != 0:
        mark = "T" if c.sign_simultaneous == 1 else "C"
    else:
        mark = {1: "t", -1: "c", 0: "·"}[c.sign]
    ratio = "—" if k.ratio is None or math.isinf(k.ratio) else f"{k.ratio:.2f}"
    return f"{mark} {ratio}"


def to_markdown(verdicts: list[AxisVerdict], crit: float, title_note: str = "") -> str:
    """One table per axis: rows are comparator x decoder, columns the axis values."""
    n_cells = sum(len(v.cells) for v in verdicts)
    within = verdicts[0].cells[0].contrast.within_event if verdicts else "none"
    lines = ["# Robustness map: comparator vs typed protection", ""]
    if title_note:
        lines += [title_note, ""]
    lines += [
        "Cell: who has lower burst-induced excess risk, then the comparator/typed excess-risk ratio.",
        f"**T** / **C**: typed / comparator lower under the simultaneous {int(100 * LEVEL)}% interval across all "
        f"{n_cells} contrasts in this map (max-|t| critical value {crit:.2f}). **t** / **c**: resolved only "
        "under the nominal per-contrast interval. **·**: unresolved.",
        f"Replicates: event-paired stratified bootstrap, within-event resampling `{within}`.",
        "Verdicts use the simultaneous intervals; the nominal verdict is shown alongside. Oracle decoders are "
        "marked; their results are not deployable.",
        "",
        f"Consistency with observations: {OBSERVATIONS_NOT_ASSESSED}.",
        "",
    ]
    for axis in dict.fromkeys(v.axis for v in verdicts):
        rows = [v for v in verdicts if v.axis == axis]
        values = [c.value for c in sorted(rows[0].cells, key=lambda c: c.value)]
        lines += [
            f"## {axis}",
            "",
            "| comparator | vs | decoder | "
            + " | ".join(_fmt_value(axis, x) for x in values)
            + " | verdict (simultaneous) | frontier | nominal verdict |",
            "|---|---|---|" + "---|" * len(values) + "---|---|---|",
        ]
        for v in rows:
            cells = sorted(v.cells, key=lambda c: c.value)
            dec = v.decoder if v.deployable else f"{v.decoder} (oracle)"
            comp = v.comparator if v.budget_matched else f"{v.comparator}*"
            verdict, fr = v.verdict(simultaneous=True)
            nominal, _ = v.verdict(simultaneous=False)
            frs = ", ".join(f"{_fmt_value(axis, a)} to {_fmt_value(axis, b)}" for a, b in fr) or "—"
            lines.append(
                f"| {comp} | {v.typed} | {dec} | "
                + " | ".join(_fmt_cell(c) for c in cells)
                + f" | {verdict} | {frs} | {nominal} |"
            )
        notes = sorted({v.note for v in rows if v.note})
        lines += [""] + [f"Note: {n}." for n in notes] + ([""] if notes else [])
    if any(not v.budget_matched for v in verdicts):
        lines += ["\\* " + "; ".join(f"{k}: {why}" for k, why in NOT_BUDGET_MATCHED.items()) + ".", ""]
    return "\n".join(lines)


def to_json(verdicts: list[AxisVerdict], crit: float) -> str:
    def num(x):
        return None if x is None or (isinstance(x, float) and math.isinf(x)) else x

    def cell(c: Cell) -> dict:
        k = c.contrast
        return {
            "value": num(c.value),
            "uncapped": math.isinf(c.value),
            "comparator_excess": k.a_value,
            "typed_excess": k.b_value,
            "diff": k.diff,
            "diff_ci_nominal": k.diff_ci,
            "diff_ci_simultaneous": c.simultaneous_ci,
            "ratio": num(k.ratio),
            "ratio_ci_nominal": k.ratio_ci,
            "sign_nominal": c.sign,
            "sign_simultaneous": c.sign_simultaneous,
        }

    out = []
    for v in verdicts:
        verdict, fr = v.verdict(True)
        nominal, fr_nom = v.verdict(False)
        out.append(
            {
                "axis": v.axis,
                "comparator": v.comparator,
                "typed": v.typed,
                "budget_matched": v.budget_matched,
                "decoder": v.decoder,
                "deployable": v.deployable,
                "admissible": [num(x) for x in v.admissible],
                "verdict_simultaneous": verdict,
                "frontiers_simultaneous": [[num(x) for x in f] for f in fr],
                "verdict_nominal": nominal,
                "frontiers_nominal": [[num(x) for x in f] for f in fr_nom],
                "note": v.note,
                "observations": v.observations,
                "cells": [cell(c) for c in sorted(v.cells, key=lambda c: c.value)],
            }
        )
    within = verdicts[0].cells[0].contrast.within_event if verdicts else "none"
    return json.dumps(
        {
            "level": LEVEL,
            "simultaneous_critical_value": crit,
            "within_event": within,
            "uncertainty": "monte_carlo_under_frozen_models",
            "map": out,
        },
        indent=1,
    )
