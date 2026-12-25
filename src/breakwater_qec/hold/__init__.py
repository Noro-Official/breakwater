"""Hold the merge: burst-aware scheduling of lattice-surgery CNOTs.

When a radiation burst is flagged, keep the CNOT's ZZ merge open for extra rounds while the burst decays,
then start the XX merge. In pre-registered circuit-level simulations (Kim 2026) this restored distance
scaling under bursts: failures of burst-hit CNOTs fell 6.3-fold per distance step with a 50-round hold and
showed no resolved decrease without it, reaching 230 times fewer failures at d = 15.

    from breakwater_qec import hold
    s = hold.HoldScheduler(distance=15)               # 50-round hold
    print(s.held.timeline(tau=30))                    # the held schedule and the burst left at each phase
    print(hold.regime(15, hold.BurstConditions(tau_rounds=30, q_phi=0.02)).report())
    r = hold.flagship()                               # recompute the paper's result from published counts
    print(r.report())

A lost ZZ parity can also be recovered by merging again, up to the moment the XX merge starts. `Controller` decides when
to pause, when a burst is confirmed and when to carry on; `erasure_test` shows what brings a lost parity back.

`assess` runs the hold on your own detection-event data; `compare_decoders` runs any decoder under it; `rerun` re-simulates published impacts with the released PACER simulator (a separate checkout).
"""

from breakwater_qec.hold.analysis import (
    DISTANCES,
    DataIntegrityError,
    FlagshipResult,
    flagship,
    paired_ratio_interval,
    suppression_factor,
    trend,
)
from breakwater_qec.hold.decoders import DecoderComparison
from breakwater_qec.hold.decoders import compare as compare_decoders
from breakwater_qec.hold.own_data import Assessment, ReplayConfig, assess
from breakwater_qec.hold.policy import Controller, Plan
from breakwater_qec.hold.recover import erasure_test
from breakwater_qec.hold.schedule import (
    DEFAULT_HOLD,
    BurstConditions,
    CnotSchedule,
    DetectionCountTrigger,
    HoldCost,
    HoldScheduler,
    RegimeCheck,
    cost,
    regime,
    triggered_failures,
)
from breakwater_qec.hold.simulator import RerunResult, find_simulator, rerun

__all__ = [
    "DecoderComparison",
    "compare_decoders",
    "Assessment",
    "ReplayConfig",
    "assess",
    "DEFAULT_HOLD",
    "DISTANCES",
    "BurstConditions",
    "CnotSchedule",
    "Controller",
    "DataIntegrityError",
    "DetectionCountTrigger",
    "FlagshipResult",
    "HoldCost",
    "HoldScheduler",
    "Plan",
    "RegimeCheck",
    "RerunResult",
    "cost",
    "erasure_test",
    "find_simulator",
    "flagship",
    "paired_ratio_interval",
    "regime",
    "rerun",
    "suppression_factor",
    "trend",
    "triggered_failures",
]
