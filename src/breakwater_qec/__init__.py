"""Breakwater: deciding where to protect, what to sense and what to tell the decoder against burst errors.

Start here:

    import breakwater_qec as bw
    result = bw.exposure(bw.Device.surface_code(5), radius_mm=[1.0, 2.0, 4.0])
    print(result.report())

Tasks: exposure, reliability, plan, burst_failure, diagnose, optimize (see breakwater_qec.api). Each returns a Result
with a table, a report, a figure and `save(folder)` for a certified, reproducible bundle.

Part of the PACER research program. This release contains the analysis foundation: event banks,
event-paired task tables, information-typed decoders, excess-risk contrasts, and stored-data checks that
recompute PACER's published cohort analyses.
"""

from breakwater_qec import hold
from breakwater_qec.api import (
    Device,
    NoiseModel,
    Result,
    SpecError,
    burst_failure,
    compare_decoders,
    decide,
    diagnose,
    diagnose_archive,
    exposure,
    optimize,
    plan,
    reliability,
    run,
    sensitivity,
    streaming_benchmark,
    stress_test,
    template,
)
from breakwater_qec.bootstrap import StratifiedEventBootstrap
from breakwater_qec.estimands import (
    Contrast,
    Effect,
    MatchedCount,
    QuietBaseline,
    Status,
    contrast,
    excess_effect,
    excess_risk,
    matched_count,
    mean_effect,
)
from breakwater_qec.events import EventBank
from breakwater_qec.information import PACER_DECODERS, DecoderSpec, InformationSet, decoder
from breakwater_qec.records import IntegrityError, TaskTable

__version__ = "0.13.0"

__all__ = [
    "hold",
    "Device",
    "NoiseModel",
    "Result",
    "SpecError",
    "burst_failure",
    "compare_decoders",
    "decide",
    "diagnose_archive",
    "streaming_benchmark",
    "diagnose",
    "exposure",
    "optimize",
    "plan",
    "reliability",
    "sensitivity",
    "stress_test",
    "run",
    "template",
    "Contrast",
    "DecoderSpec",
    "Effect",
    "MatchedCount",
    "excess_effect",
    "matched_count",
    "mean_effect",
    "EventBank",
    "InformationSet",
    "IntegrityError",
    "PACER_DECODERS",
    "QuietBaseline",
    "Status",
    "StratifiedEventBootstrap",
    "TaskTable",
    "contrast",
    "decoder",
    "excess_risk",
]
