"""Refuse to match error models that matching cannot represent.

Matching decoders need every error to split into pieces with one or two detectors. Surface and repetition
codes always do. Color codes, most qLDPC codes and some lattice-surgery schedules do not, and Stim's
`ignore_decomposition_failures=True` plus PyMatching then drop those errors without saying so: the matcher
still returns predictions, and they get worse as the code grows. Every matcher Breakwater builds goes
through this module, which raises `UnmatchableModelError` instead.
"""

from __future__ import annotations

import warnings

POLICIES = ("raise", "warn", "ignore")


class UnmatchableModelError(ValueError):
    """The error model contains errors that a matching decoder cannot use.

    Attributes
    ----------
    dropped, total : float
        Summed probability of the errors matching would drop, and of all errors.
    """

    def __init__(self, message: str, dropped: float, total: float):
        super().__init__(message)
        self.dropped, self.total = dropped, total

    def __reduce__(self):  # keeps the extra arguments when a worker process raises it
        return type(self), (self.args[0], self.dropped, self.total)


def report(dropped: float, total: float, policy: str = "raise") -> None:
    """Apply a policy ("raise", "warn" or "ignore") to an amount of dropped error probability."""
    if policy not in POLICIES:
        raise ValueError(f"on_unmatchable must be one of {', '.join(POLICIES)}, got {policy!r}")
    if dropped <= 0 or policy == "ignore":
        return
    msg = (
        f"matching cannot represent this circuit's error model: errors carrying {dropped:.3g} of its "
        f"{total:.3g} total error probability ({dropped / total:.2%}) do not split into pieces with one or "
        "two detectors, and a matcher would silently ignore them. This is expected for color codes and "
        "qLDPC codes. Use BurstAwareDecoder or burst_decoder with decoder='tesseract' or 'bposd', or pass on_unmatchable='warn' or 'ignore' "
        "if you want the approximate matcher anyway"
    )
    if policy == "raise":
        raise UnmatchableModelError(msg, dropped, total)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def dropped_probability(dem) -> tuple[float, float]:
    """(dropped, total): summed error probability matching cannot use, and the sum over all errors.

    An error is unusable when any of its components has no detector or more than two.
    """
    dropped = total = 0.0
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        total += p
        size, bad = 0, False
        for t in inst.targets_copy():
            if t.is_separator():
                bad |= not 1 <= size <= 2
                size = 0
            elif t.is_relative_detector_id():
                size += 1
        if bad or not 1 <= size <= 2:
            dropped += p
    return dropped, total


def matcher_for(source, on_unmatchable: str = "raise", correlated: bool = False):
    """A `pymatching.Matching` for a circuit or a decomposed detector error model, checked first.
    `correlated=True` gives PyMatching's correlated matching."""
    import pymatching

    dem = source
    if hasattr(source, "detector_error_model"):
        dem = source.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    report(*dropped_probability(dem), on_unmatchable)
    if correlated:
        from .burst_reweight import correlated_matching

        return correlated_matching(dem)
    return pymatching.Matching.from_detector_error_model(dem)
