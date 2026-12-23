"""Stored-data golden checks: recompute PACER's published cohort analyses with Breakwater's own estimators.

These checks verify the analysis layer only (loading, pairing, estimands, bootstrap). They do not rerun
the burst simulation; regeneration tests that rerun sampled events through the native simulator are a
separate suite.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from breakwater_pacer.archive import Cohort, load_cohort
from breakwater_qec.bootstrap import StratifiedEventBootstrap
from breakwater_qec.estimands import Contrast, QuietBaseline, Status, contrast

PRECISION_DECODERS = ("D0", "D0C", "F", "FC")
EQUIVALENCE_MARGIN = {9: 1.10, 13: 1.33}
LEGACY_CLASS = {
    Status.B_LOWER: "typed better",
    Status.A_LOWER: "comparator better",
    Status.UNRESOLVED: "unresolved",
}


@dataclass
class CheckResult:
    name: str
    compared: int
    differences: list[str]

    @property
    def passed(self) -> bool:
        return self.compared > 0 and not self.differences


def _close(x, y, rel_tol=1e-9) -> bool:
    if x is None or y is None:
        return x is y
    if math.isinf(x) or math.isinf(y):
        return x == y
    if math.isnan(x) or math.isnan(y):
        return math.isnan(x) and math.isnan(y)
    return math.isclose(x, y, rel_tol=rel_tol, abs_tol=1e-15)


def _compare(label: str, stored: dict, c: Contrast, fields: tuple[str, ...]) -> list[str]:
    ours = {
        "a": c.a_value,
        "b": c.b_value,
        "diff": c.diff,
        "diff_ci": c.diff_ci,
        "ratio": c.ratio,
        "ratio_ci": c.ratio_ci,
    }
    out = []
    for f in fields:
        if f == "class":
            margin_class = f"equivalent within {c.margin:g}" if c.status is Status.EQUIVALENT else None
            mine = margin_class or LEGACY_CLASS[c.status]
            if mine != stored[f]:
                out.append(f"{label}/class: stored {stored[f]!r}, recomputed {mine!r}")
            continue
        s, m = stored[f], ours[f]
        pairs = zip(s, m) if isinstance(s, list) and isinstance(m, list) else [(s, m)]
        if not all(_close(a, b) for a, b in pairs):
            out.append(f"{label}/{f}: stored {s!r}, recomputed {m!r}")
    return out


def precision_contrasts(cohort: Cohort, archive: Path) -> dict[str, Contrast]:
    """Shallow and deep against typed, per decoder (Fig. 2a at d = 9, Fig. 5a at d = 13)."""
    d = cohort.d
    boot = StratifiedEventBootstrap(cohort.bank)
    baseline = QuietBaseline.from_pacer_json(
        archive / f"quiet_d{d}_p2.json",
        cohort.tm("typed_paper"),
        PRECISION_DECODERS,
        jeffreys_seed=20261030 + d,
    )
    out = {}
    for dec in PRECISION_DECODERS:
        for arm in ("shallow", "deep"):
            c = contrast(cohort.table, boot, arm, "typed_paper", dec, baseline, margin=EQUIVALENCE_MARGIN[d])
            out[f"{arm} vs typed|{dec}"] = c
    return out


def regime_contrasts(cohort: Cohort, archive: Path, keys: list[str]) -> dict[str, Contrast]:
    """Contrasts `a - b|decoder` across the regime axes (Fig. 5b,c), with point quiet baselines."""
    boot = StratifiedEventBootstrap(cohort.bank)
    out = {}
    for key in keys:
        pair, dec = key.rsplit("|", 1)
        a, b = pair.split(" - ")
        baseline = QuietBaseline.from_pacer_json(archive / "quiet_d9.json", cohort.tm(a), ("D0", "F"))
        c = contrast(cohort.table, boot, a, b, dec, baseline, baseline_draws=False)
        if c.ratio is None:
            c.ratio = math.inf  # the regime analysis reports a zero comparator as an infinite ratio
        out[key] = c
    return out


def run(archive: Path) -> list[CheckResult]:
    """Runs every stored-data check and returns one result per cohort."""
    results = []
    stored = json.loads((archive / "precision_analysis.json").read_text())
    for name in ("precision_d9", "precision_d13"):
        cohort = load_cohort(archive, name)
        diffs, n = [], 0
        for key, c in precision_contrasts(cohort, archive).items():
            diffs += _compare(
                f"{name}/{key}",
                stored[name]["comparisons"][key],
                c,
                ("diff", "diff_ci", "ratio", "ratio_ci", "class"),
            )
            n += 1
        results.append(CheckResult(name, n, diffs))
    regime_stored = json.loads((archive / "regime" / "analysis.json").read_text())["contrast"]
    cohort = load_cohort(archive, "regime")
    diffs, n = [], 0
    for key, c in regime_contrasts(cohort, archive, list(regime_stored)).items():
        diffs += _compare(
            f"regime/{key}", regime_stored[key], c, ("a", "b", "diff", "diff_ci", "ratio", "ratio_ci")
        )
        n += 1
    results.append(CheckResult("regime", n, diffs))
    return results


# ------------------------------------------------------------------------------ protection-count sweep
COUNT_SWEEP_SEED = 20261106
COUNT_SWEEP_REFERENCE = ("n168|shallow", 168)


def count_sweep_result(study_dir: Path):
    """Protected count at which typed matches shallow-168 excess risk under D0C (Table I, Fig. 2b)."""
    from breakwater_qec.estimands import matched_count
    from breakwater_qec.events import EventBank
    from breakwater_qec.records import TaskTable

    stored = json.loads((study_dir / "RESULTS.json").read_text())
    study = json.loads((study_dir / "study.json").read_text())
    bank = EventBank.from_npz(study_dir / study["events_file"])
    table = TaskTable.from_count_csv(study_dir / "per_event_counts.csv.gz", bank.n, "D0C")
    boot = StratifiedEventBootstrap(bank, seed=COUNT_SWEEP_SEED)
    baseline = QuietBaseline.from_pacer_json(
        study_dir / "quiet_d9.json", 9, ("D0", "D0C"), jeffreys_seed=COUNT_SWEEP_SEED + 1
    )
    family = {int(n): f"n{n}|typed" for n in stored["protected_counts"]}
    ref_arm, ref_count = COUNT_SWEEP_REFERENCE
    return matched_count(table, boot, family, ref_arm, ref_count, "D0C", baseline), stored


def _check_count_sweep(study_dir: Path) -> CheckResult:
    m, stored = count_sweep_result(study_dir)
    s = stored["decoders"]["D0C"]
    pairs = {
        "typed_excess": (s["typed_excess"], m.family_excess),
        "target": (s["target"], m.reference_excess),
        "n_star": (s["n_star"], m.n_star),
        "n_star_ci": (s["n_star_ci"], m.n_star_ci),
        "saving": (s["saving"], m.saving),
        "saving_ci": (s["saving_ci"], m.saving_ci),
        "bootstrap_lower_edge_fraction": (s["bootstrap_lower_edge_fraction"], m.lower_edge_fraction),
        "bootstrap_upper_edge_fraction": (s["bootstrap_upper_edge_fraction"], m.upper_edge_fraction),
    }
    diffs = []
    for name, (a, b) in pairs.items():
        seq = zip(a, b) if isinstance(a, list) else [(a, b)]
        if not all(_close(x, y) for x, y in seq):
            diffs.append(f"count_sweep/{name}: stored {a!r}, recomputed {b!r}")
    return CheckResult("count_sweep", len(pairs), diffs)


# ----------------------------------------------------------------- d = 13 population decoder study (v1.1)
POPULATION_SEED = 20261114
POPULATION_N_HEADLINE = 8


def population_effects(export: Path) -> dict:
    """Recomputes the population study's primary rates, worst-input objectives and headline effects."""
    from breakwater_qec.estimands import excess_effect, mean_effect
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
    lays, decs, fc = ("deep", "typed_K7"), ("D0C", "FC_comp"), "FC_comp"
    rates = {
        f"{l}|{d}": mean_effect(table, boot, f"{l}|{d}", [(1.0, l, d, "X")], "obs1")
        for l in lays
        for d in decs
    }
    r_ex = {
        f"{l}|{d}": excess_effect(table, boot, baseline, f"R_ex {l}|{d}", [(1.0, l, d)])
        for l in lays
        for d in decs
    }
    sec = lambda c, l, d: (c, l, d, "X")  # noqa: E731
    head = {
        "Delta_D0C (typed - deep), X second": mean_effect(
            table, boot, "", [sec(1.0, "typed_K7", "D0C"), sec(-1.0, "deep", "D0C")], "obs1"
        ),
        "Delta_FC (typed - deep), X second": mean_effect(
            table, boot, "", [sec(1.0, "typed_K7", fc), sec(-1.0, "deep", fc)], "obs1"
        ),
        "I = Delta_FC - Delta_D0C, X second (PRIMARY)": mean_effect(
            table,
            boot,
            "",
            [
                sec(1.0, "typed_K7", fc),
                sec(-1.0, "deep", fc),
                sec(-1.0, "typed_K7", "D0C"),
                sec(1.0, "deep", "D0C"),
            ],
            "obs1",
        ),
        "R_ex FC - D0C, deep": excess_effect(
            table, boot, baseline, "", [(1.0, "deep", fc), (-1.0, "deep", "D0C")]
        ),
        "R_ex FC - D0C, typed_K7": excess_effect(
            table, boot, baseline, "", [(1.0, "typed_K7", fc), (-1.0, "typed_K7", "D0C")]
        ),
        "R_ex deep - typed, D0C": excess_effect(
            table, boot, baseline, "", [(1.0, "deep", "D0C"), (-1.0, "typed_K7", "D0C")]
        ),
        "R_ex deep - typed, FC": excess_effect(
            table, boot, baseline, "", [(1.0, "deep", fc), (-1.0, "typed_K7", fc)]
        ),
        "R_ex interaction [(typed-deep)_FC - (typed-deep)_D0C]": excess_effect(
            table,
            boot,
            baseline,
            "",
            [(1.0, "typed_K7", fc), (-1.0, "deep", fc), (-1.0, "typed_K7", "D0C"), (1.0, "deep", "D0C")],
        ),
    }
    for k, e in head.items():
        e.label = k
    return {"rates": rates, "R_ex": r_ex, "headline": head}


def _check_population(export: Path) -> CheckResult:
    stored = json.loads((export / "ANALYSIS.json").read_text())
    ours = population_effects(export)
    diffs, n = [], 0

    def cmp(label, s, e, bonferroni=False):
        nonlocal n
        n += 1
        mine = {"point": e.point, "ci95": e.ci95, "se_boot": e.se}
        if bonferroni:
            mine["ci_bonferroni"] = e.ci(0.05 / POPULATION_N_HEADLINE)
        for f, v in mine.items():
            a = s[f]
            seq = zip(a, v) if isinstance(a, list) else [(a, v)]
            if not all(_close(x, y) for x, y in seq):
                diffs.append(f"population/{label}/{f}: stored {a!r}, recomputed {v!r}")

    for k, e in ours["rates"].items():
        cmp(f"rate {k}", stored["primary_X_second"]["rates"][k], e)
    for k, e in ours["R_ex"].items():
        cmp(f"R_ex {k}", stored["practical_R_ex"][k]["R_ex"], e)
    for k, e in ours["headline"].items():
        cmp(k, stored["headline_contrasts"][k], e, bonferroni=True)
    return CheckResult("population_d13", n, diffs)


def run_all(archive: Path, population_export: Path | None = None) -> list[CheckResult]:
    """Every stored-data check available: the three p1 cohorts, the count sweep and, if found, the population."""
    results = run(archive)
    count_dir = archive.parent / "count_sweep"
    if (count_dir / "RESULTS.json").is_file():
        results.append(_check_count_sweep(count_dir))
    if population_export is not None:
        results.append(_check_population(population_export))
    return results
