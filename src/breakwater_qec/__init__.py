"""Breakwater: deciding where to protect, what to sense and what to tell the decoder against burst errors.

Start here:

    import breakwater_qec as bw
    result = bw.exposure(bw.Device.surface_code(5), radius_mm=[1.0, 2.0, 4.0])
    print(result.report())

On your own Stim circuit (works with PyMatching and sinter; see docs/STIM.md):

    noisy = bw.add_bursts(circuit, preset="sycamore_2022", onset=5)
    matcher = bw.burst_matching(circuit, preset="sycamore_2022", onset=5)   # a pymatching.Matching
    decoder = bw.BurstAwareMatching(circuit, preset="sycamore_2022")        # no trigger needed

Tasks: exposure, reliability, plan, burst_failure, diagnose, optimize (see breakwater_qec.api). Each returns a Result
with a table, a report, a figure and `save(folder)` for a certified, reproducible bundle.

Part of the PACER research program. This release contains the analysis foundation: event banks,
event-paired task tables, information-typed decoders, excess-risk contrasts, and stored-data checks that
recompute PACER's published cohort analyses.
"""

from breakwater_qec import hold, sinter_decoders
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
from breakwater_qec.burst_presets import table as presets
from breakwater_qec.drop_in import (
    BurstAwareDecoder,
    BurstAwareMatching,
    add_bursts,
    burst_decoder,
    burst_matching,
    preset_burst,
    with_line_coords,
)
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
from breakwater_qec.evaluate import evaluate
from breakwater_qec.events import EventBank
from breakwater_qec.information import PACER_DECODERS, DecoderSpec, InformationSet, decoder
from breakwater_qec.joint import optimize_joint
from breakwater_qec.matchability import UnmatchableModelError
from breakwater_qec.records import IntegrityError, TaskTable
from breakwater_qec.stim_burst import Burst
from breakwater_qec.stream import StreamDecoder

__version__ = "0.15.0.dev0"

__all__ = [
    "hold",
    "sinter_decoders",
    "evaluate",
    "Burst",
    "presets",
    "add_bursts",
    "burst_decoder",
    "burst_matching",
    "BurstAwareDecoder",
    "BurstAwareMatching",
    "StreamDecoder",
    "UnmatchableModelError",
    "preset_burst",
    "with_line_coords",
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
    "optimize_joint",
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
