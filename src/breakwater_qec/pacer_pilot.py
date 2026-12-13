"""Import conditional risks from the PACER distance-nine substitution pilot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .joint import Budget, Outcome, Policy, Scenario, Search, optimize_joint


def optimize_pacer_substitution(
    analysis_path: str | Path,
    *,
    burst_probability: float,
    target_failure: float,
    constraints: Budget,
    mode: str = "upper",
    workload: str | None = None,
) -> Search:
    """Score deployable PACER pilot policies across both logical bases.

    The supplied burst probability is applied to separate X- and Z-basis
    scenarios. The optimizer then uses the worse basis for each policy.
    Oracle decoders are omitted even though the analysis contains their rows.
    """
    path = Path(analysis_path)
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "pacer.substitution_analysis/1":
        raise ValueError("unsupported PACER substitution analysis format")
    records = payload.get("optimizer_inputs", {}).get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("analysis has no optimizer input records")

    policies: dict[str, Policy] = {}
    scenarios: dict[str, Scenario] = {}
    outcomes: list[Outcome] = []
    for row in records:
        if row.get("deployable") is not True:
            continue
        name = str(row["policy"])
        scenario_name = str(row["scenario"])
        protected = tuple(int(site) for site in row["protected"])
        policy = Policy(
            name=name,
            protected=protected,
            schedule=str(row["schedule"]),
            decoder=str(row["decoder"]),
        )
        prior = policies.setdefault(name, policy)
        if prior != policy:
            raise ValueError(f"policy metadata changes between records: {name}")
        scenario = Scenario(scenario_name, burst_probability)
        old_scenario = scenarios.setdefault(scenario_name, scenario)
        if old_scenario != scenario:
            raise ValueError(f"scenario metadata changes between records: {scenario_name}")
        outcomes.append(
            Outcome(
                policy=name,
                scenario=scenario_name,
                quiet=float(row["quiet"]),
                burst=float(row["burst"]),
                source=str(row["source"]),
                quiet_overhead=float(row["quiet_overhead"]),
                burst_overhead=float(row["burst_overhead"]),
                quiet_upper=float(row["quiet_upper"]) if row.get("quiet_upper") is not None else None,
                burst_upper=float(row["burst_upper"]) if row.get("burst_upper") is not None else None,
            )
        )

    if not policies or not scenarios:
        raise ValueError("analysis has no deployable decoder policies")
    study_id = str(payload.get("study_id", "PACER substitution"))
    return optimize_joint(
        workload=workload or f"{study_id} distance-nine CNOT",
        policies=policies.values(),
        scenarios=scenarios.values(),
        outcomes=outcomes,
        constraints=constraints,
        target_failure=target_failure,
        mode=mode,
    )
