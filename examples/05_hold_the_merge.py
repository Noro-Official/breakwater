"""Hold the merge: schedule a lattice-surgery CNOT around a radiation burst, and reproduce the evidence.

When a burst is flagged, keep the CNOT's ZZ merge open for 50 extra rounds while the burst decays, then
start the XX merge. No extra qubits, no hardware change, the same decoder. This example

1. builds the standard and held schedules for d = 15 and shows how much of the burst is left at each phase;
2. checks a planned use against the conditions under which the hold was measured to help;
3. calibrates a syndrome-only trigger on burst-free detection counts;
4. recomputes the paper's main result (Kim 2026) from the published per-impact counts.

Runs in a few seconds with numpy and scipy only.
"""

import numpy as np

from breakwater_qec import hold

# 1. Schedules. Rounds count from 0; the burst starts at round d - 1 as in the published studies.
scheduler = hold.HoldScheduler(distance=15, hold=50)
print(scheduler.standard.timeline(tau=30))
print(scheduler.held.timeline(tau=30))
print(
    f"burst left when the XX merge starts: {scheduler.standard.excess_at_xx_start(30):.2f} of peak "
    f"without the hold, {scheduler.held.excess_at_xx_start(30):.2f} with it\n"
)

# 2. Is this use inside the tested regime? A d = 9 code with a weak, slow burst is not.
print(hold.regime(15, hold.BurstConditions(amplitude_scale=1.0, tau_rounds=30, q_phi=0.02)).report())
print(hold.regime(9, hold.BurstConditions(amplitude_scale=0.5, tau_rounds=80, q_phi=0.02)).report())
c = hold.cost(15, bursts_per_minute=1, false_triggers_per_burst=10)
print(f"\ncost: {c.duration_ratio:.2f}x a CNOT's duration when held; {c.runtime_fraction:.1g} of runtime\n")

# 3. A trigger from detection counts. Here the counts are synthetic stand-ins for burst-free shots of your
#    device (shots x rounds of syndrome detection events); use your own.
rng = np.random.default_rng(7)
quiet = rng.poisson(6, size=(50_000, scheduler.standard.rounds))
trigger = hold.DetectionCountTrigger.calibrate(quiet, scheduler.standard, max_false_trigger=0.01)
print(
    f"trigger threshold {trigger.threshold} (fires on {trigger.fires(quiet, scheduler.standard).mean():.2%} of quiet shots)"
)
burst = quiet[:5].copy()
burst[:, 14:20] += 25  # a burst raising detection counts before the decision round
print(
    "hold on these burst shots:", hold.HoldScheduler(15, trigger=trigger).decide(counts=burst).tolist(), "\n"
)

# 4. The paper's result, recomputed from the published counts and checked against them.
result = hold.flagship()
print(result.report())
