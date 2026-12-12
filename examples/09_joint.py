"""Exact synthetic repetition-code search and a separate PACER count replay."""

from itertools import combinations, product

import breakwater_qec as bw
from breakwater_qec.hold.analysis import load, mb_arms
from breakwater_qec.hold.schedule import CnotSchedule
from breakwater_qec.joint import Budget, Outcome, Policy, Scenario


def pacer():
    """Always extend vs standard, no sensor or event information at decision time."""
    arm = mb_arms()[9]
    quiet = load("p4_qc.json")["distances"]["9"]
    models = [Scenario("rare", 1e-4), Scenario("stress", 0.02)]
    policies = [Policy("standard"), Policy("hold50", schedule="always hold 50")]
    overhead = 50 / CnotSchedule(distance=9).rounds
    rows = []
    for s in models:
        rows.extend(
            [
                Outcome("standard", s.name, quiet["base_quiet_rate"], arm.normal_rate, "P4-QC and P4-MB d9"),
                Outcome(
                    "hold50",
                    s.name,
                    quiet["hold_quiet_rate"],
                    arm.held_rate,
                    "P4-QC and P4-MB d9",
                    overhead,
                    overhead,
                ),
            ]
        )
    return bw.optimize_joint(
        workload="PACER d9 CNOT, illustrative prevalence",
        policies=policies,
        scenarios=models,
        outcomes=rows,
        constraints=Budget(0, 1.4, 0),
        target_failure=0.0002,
        mode="estimate",
    )


def conditional(p, burst, residual):
    """Enumerate flags and all eight X masks. The decoder receives only parity checks and an allowed flag."""
    flag_rate = (0.9 if burst else 0.005) if p.sensor != "none" else 0
    failure = cost = 0.0
    for flag in (False, True):
        weight = flag_rate if flag else 1 - flag_rate
        wait = p.schedule == "defer" and flag
        cost += weight * 0.5 * wait
        probs = [
            0.002
            + 0.001 * wait
            + (0.42 * (residual if wait else 1) * (0.1 if i in p.protected else 1) if burst and i < 2 else 0)
            for i in range(3)
        ]
        for a, b, c in product((0, 1), repeat=3):
            prob = weight
            for bit, rate in zip((a, b, c), probs, strict=True):
                prob *= rate if bit else 1 - rate
            syndrome = (a ^ b, b ^ c)
            # On 01, two adjacent flips and a single flip on site 2 are indistinguishable.
            flip_first = syndrome == (1, 0) or (syndrome == (0, 1) and flag and p.decoder == "flagged")
            if a != flip_first:
                failure += prob
    return failure, cost


def synthetic():
    models = [Scenario("fast", 0.01), Scenario("slow", 0.01)]
    policies = []
    rows = []
    for k in range(4):
        for sites in combinations(range(3), k):
            for sensor, wait, decode in product((False, True), repeat=3):
                if not sensor and (wait or decode):
                    continue
                name = f"sites={sites}/sensor={int(sensor)}/wait={int(wait)}/flagdecode={int(decode)}"
                p = Policy(
                    name,
                    sites,
                    "defer" if wait else "standard",
                    "flag" if sensor else "none",
                    "flagged" if decode else "majority",
                    latency=int(sensor),
                    schedule_input="sensor" if wait else "fixed",
                    decoder_input="sensor" if decode else "syndrome",
                )
                policies.append(p)
                q, qcost = conditional(p, False, 0)
                for s, residual in zip(models, (0.15, 0.55), strict=True):
                    b, bcost = conditional(p, True, residual)
                    rows.append(Outcome(name, s.name, q, b, "exact synthetic X masks", qcost, bcost, q, b))
    return bw.optimize_joint(
        workload="Synthetic three-site repetition memory",
        policies=policies,
        scenarios=models,
        outcomes=rows,
        constraints=Budget(0, 0.008, 1),
        target_failure=1e-4,
    )


if __name__ == "__main__":
    for result in (pacer(), synthetic()):
        print(result.report())
        print("Pareto policies:", len(result.frontier))

    demo = synthetic()
    for label, subset in [
        ("no sensor", [p.name for p in demo.policies if p.sensor == "none"]),
        ("majority only", [p.name for p in demo.policies if p.decoder == "majority"]),
        ("all policies", [p.name for p in demo.policies]),
    ]:
        best = demo.restrict(subset).best
        print(label, best.policy.name if best else "unresolved")
