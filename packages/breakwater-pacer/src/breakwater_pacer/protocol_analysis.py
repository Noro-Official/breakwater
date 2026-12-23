"""The shared core of every frozen-protocol analysis: layout comparisons and the decision rule.

`rerun.analyze` (the d = 9 five-round confirmatory study) and `m3_analysis.analyze` (the M3 chain study)
both call this, so a protocol's comparisons and decision are computed one way. The archived confirmatory
result is reproduced exactly from its shards (tests/test_protocol_analysis.py).
"""

from __future__ import annotations

import numpy as np

from breakwater_qec.bootstrap import StratifiedEventBootstrap, interval
from breakwater_qec.estimands import QuietBaseline, contrast
from breakwater_qec.records import TaskTable


def compare(
    table: TaskTable,
    boot: StratifiedEventBootstrap,
    baseline: QuietBaseline,
    comparisons: list[dict],
    *,
    within_event: str,
    baseline_draws: bool = True,
    reference_key: str = "reference_excess",
) -> list[dict]:
    """One row per comparison 'comparator - reference' under its decoder; the first is the primary.

    Every row carries a 95% interval and a Bonferroni interval over all listed comparisons.
    """
    alpha_family = 0.05 / len(comparisons)
    rows = []
    for i, cmp in enumerate(comparisons):
        comp, ref = [x.strip() for x in cmp["comparison"].split("-")]
        c = contrast(
            table,
            boot,
            comp,
            ref,
            cmp["decoder"],
            baseline,
            baseline_draws=baseline_draws,
            within_event=within_event,
        )
        rows.append(
            {
                "comparison": cmp["comparison"],
                "decoder": cmp["decoder"],
                "deployable": c.deployable,
                "primary": i == 0,
                "comparator_excess": c.a_value,
                reference_key: c.b_value,
                "diff": c.diff,
                "diff_ci95": c.diff_ci,
                "ratio": c.ratio,
                "ratio_ci95": c.ratio_ci,
                "diff_ci_bonferroni": interval(np.asarray(c.diff_replicates), 1 - alpha_family),
            }
        )
    return rows


def decide(rule: dict, primary: dict) -> str:
    """The frozen rule on the primary comparison's 95% interval of the difference."""
    lo, hi = primary["diff_ci95"]
    if hi < 0:
        return rule["interval_below_zero"]
    if lo > 0:
        return rule["interval_above_zero"]
    return rule["otherwise"]
