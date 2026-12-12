"""Finite PACER policy search over complete, jointly evaluated operating policies."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path


def _check(x: float, name: str, maximum: float = math.inf) -> None:
    if isinstance(x, bool) or not math.isfinite(x) or not 0 <= x <= maximum:
        raise ValueError(f"invalid {name}: {x}")


@dataclass(frozen=True)
class Policy:
    """A fixed design and causal rules, shared across all evaluation scenarios."""

    name: str
    protected: tuple[int, ...] = ()
    schedule: str = "standard"
    sensor: str = "none"
    decoder: str = "standard"
    extra_qubits: int = 0
    latency: int = 0
    schedule_input: str = "fixed"
    decoder_input: str = "syndrome"

    def __post_init__(self):
        for x in (*self.protected, self.extra_qubits, self.latency):
            if type(x) is not int or x < 0:
                raise ValueError("sites, qubits and latency must be nonnegative integers")
        if len(set(self.protected)) != len(self.protected):
            raise ValueError("duplicate protected site")
        if not all(s.strip() for s in (self.name, self.schedule, self.sensor, self.decoder)):
            raise ValueError("empty policy metadata")


@dataclass(frozen=True)
class Scenario:
    """One physical model and probability of a burst affecting the operation."""

    name: str
    burst_probability: float

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("empty scenario")
        _check(self.burst_probability, "burst probability", 1)


@dataclass(frozen=True)
class Outcome:
    """Full policy conditional risks and fractional runtime costs, including missed/false triggers."""

    policy: str
    scenario: str
    quiet: float
    burst: float
    source: str
    quiet_overhead: float = 0
    burst_overhead: float = 0
    quiet_upper: float | None = None
    burst_upper: float | None = None

    def __post_init__(self):
        if not self.source.strip():
            raise ValueError("source required")
        for rate, upper in ((self.quiet, self.quiet_upper), (self.burst, self.burst_upper)):
            _check(rate, "rate", 1)
            if upper is not None:
                _check(upper, "upper bound", 1)
                if upper < rate:
                    raise ValueError("upper bound below estimate")
        for cost in (self.quiet_overhead, self.burst_overhead):
            _check(cost, "overhead")


@dataclass(frozen=True)
class Budget:
    extra_qubits: int
    runtime_overhead: float
    trigger_latency_rounds: int
    protected_sites: int | None = None

    def __post_init__(self):
        limits = [self.extra_qubits, self.trigger_latency_rounds]
        if self.protected_sites is not None:
            limits.append(self.protected_sites)
        for x in limits:
            if type(x) is not int or x < 0:
                raise ValueError("invalid resource limit")
        _check(self.runtime_overhead, "runtime budget")


@dataclass(frozen=True)
class Score:
    policy: Policy
    risk: float
    overhead: float
    worst_scenario: str
    meets_target: bool

    @property
    def costs(self) -> tuple[float, ...]:
        return (
            len(self.policy.protected),
            self.policy.extra_qubits,
            self.overhead,
            self.policy.latency,
            self.risk,
        )


@dataclass(frozen=True)
class Search:
    workload: str
    target_failure: float
    constraints: Budget
    mode: str
    scenarios: tuple[Scenario, ...]
    policies: tuple[Policy, ...]
    outcomes: tuple[Outcome, ...]
    scores: tuple[Score, ...]
    frontier: tuple[Score, ...]
    excluded: dict[str, str]

    @property
    def best(self) -> Score | None:
        return next((s for s in self.scores if s.meets_target), None)

    def restrict(self, names: Iterable[str], *, constraints: Budget | None = None) -> Search:
        """Re-score a nonempty subset (e.g. without sensors) on the identical scenario bank."""
        keep = set(names)
        if keep - {p.name for p in self.policies}:
            raise ValueError("unknown policy")
        return optimize_joint(
            workload=self.workload,
            policies=[p for p in self.policies if p.name in keep],
            outcomes=[r for r in self.outcomes if r.policy in keep],
            scenarios=self.scenarios,
            constraints=constraints or self.constraints,
            target_failure=self.target_failure,
            mode=self.mode,
        )

    def report(self) -> str:
        best = self.best
        lines = [
            f"{self.workload} | {self.mode} | target {self.target_failure:g}",
            "Minimum protected sites among evaluated feasible policies: "
            + (f"{len(best.policy.protected)} ({best.policy.name})" if best else "no demonstrated solution"),
            "policy | protected | extra qubits | worst overhead | worst risk | limiting scenario | meets",
        ]
        for s in self.scores:
            p = s.policy
            lines.append(
                f"{p.name} | {len(p.protected)} | {p.extra_qubits} | {s.overhead:.4%} | {s.risk:.7g} | {s.worst_scenario} | {s.meets_target}"
            )
        lines.extend(f"Excluded {k}: {v}" for k, v in self.excluded.items())
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _reason(p: Policy, b: Budget) -> str:
    if p.schedule_input not in ("fixed", "prefix", "sensor") or p.decoder_input not in ("syndrome", "sensor"):
        return "unsupported or oracle information"
    if "sensor" in (p.schedule_input, p.decoder_input) and p.sensor == "none":
        return "sensor unavailable"
    if p.latency > b.trigger_latency_rounds:
        return "latency budget"
    if p.extra_qubits > b.extra_qubits:
        return "qubit budget"
    if b.protected_sites is not None and len(p.protected) > b.protected_sites:
        return "protection budget"
    return ""


def _dominates(a: Score, b: Score) -> bool:
    return a.costs != b.costs and all(x <= y for x, y in zip(a.costs, b.costs, strict=True))


def optimize_joint(
    *,
    workload: str,
    policies: Iterable[Policy],
    scenarios: Iterable[Scenario],
    outcomes: Iterable[Outcome],
    constraints: Budget,
    target_failure: float,
    mode: str = "upper",
) -> Search:
    """Minimize protection subject to risk and budget in EVERY named scenario.

    Upper mode requires caller-supplied simultaneous bounds. Estimate mode is exploratory.
    Submit one workload and common scenario bank per call. Never multiply marginal effects.
    """
    _check(target_failure, "target_failure", 1)
    if mode not in ("upper", "estimate") or not workload.strip():
        raise ValueError("expected a workload and mode upper or estimate")
    ps, ss, rows = tuple(policies), tuple(scenarios), tuple(outcomes)
    names = {p.name for p in ps}
    models = {s.name for s in ss}
    if not ps or not ss or len(names) != len(ps) or len(models) != len(ss):
        raise ValueError("expected nonempty unique policies and scenarios")
    data: dict[tuple[str, str], Outcome] = {}
    for r in rows:
        key = (r.policy, r.scenario)
        if key in data or r.policy not in names or r.scenario not in models:
            raise ValueError(f"duplicate or unknown outcome {key}")
        data[key] = r
    scores: list[Score] = []
    excluded: dict[str, str] = {}
    for p in ps:
        reason = _reason(p, constraints)
        if reason:
            excluded[p.name] = reason
            continue
        risks = []
        costs = []
        for s in ss:
            row = data.get((p.name, s.name))
            if row is None:
                excluded[p.name] = f"missing scenario {s.name}"
                break
            q, b = (row.quiet_upper, row.burst_upper) if mode == "upper" else (row.quiet, row.burst)
            if q is None or b is None:
                excluded[p.name] = f"missing bounds in {s.name}"
                break
            pi = s.burst_probability
            risks.append(((1 - pi) * q + pi * b, s.name))
            costs.append((1 - pi) * row.quiet_overhead + pi * row.burst_overhead)
        else:
            risk, model = max(risks)
            cost = max(costs)
            if cost > constraints.runtime_overhead:
                excluded[p.name] = "runtime budget"
                continue
            scores.append(Score(p, risk, cost, model, risk <= target_failure))
    scores.sort(key=lambda a: (a.costs, a.policy.name))
    front = tuple(a for a in scores if not any(_dominates(b, a) for b in scores))
    return Search(workload, target_failure, constraints, mode, ss, ps, rows, tuple(scores), front, excluded)
