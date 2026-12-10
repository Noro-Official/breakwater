"""Would holding the merge help on your device? Assess the hold on detection-event data.

Replace the synthetic counts below with your own: per-round syndrome detection counts on one time-ordered
timeline (or use `own_data.load_counts("run.b8", circuit="memory.stim")` for Stim detection events).
This example replays at d = 3 so it runs in under a minute; use the default d = 9 for a real assessment.
"""

from breakwater_qec.hold import own_data

counts = own_data.synthetic_counts(rounds=100_000, detectors_per_round=80, bursts=6, tau_rounds=20, seed=1)

assessment = own_data.assess(
    counts,
    detectors_per_round=80,
    distance=3,
    hold=20,
    replay=own_data.ReplayConfig(distance=3, hold=20, shots=500, max_bursts=4),
)
print(assessment.report())
for b in assessment.bursts:
    print(
        f"burst at round {b.start}: decay {b.tau_rounds:.1f} rounds, peak excess {b.peak_excess:.3f} per detector"
    )
