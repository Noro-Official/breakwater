"""Second opinions for uncertain shots: how sure matching is of each answer, and which shots it is unsure of.

Matching returns the likeliest set of errors. If the likeliest set that gives a *different* logical answer is almost
as likely, the answer is close to a coin toss. The difference between the two weights is the gap, in natural-log
units: a gap of 2 means matching puts the odds at about e^2 = 7 to 1. (It is a ranking more than a probability,
because matching weighs single error sets, not all the sets that give an answer.)

`BurstAwareDecoder(circuit, recheck="tesseract")` decodes the shots with a small gap again with a slower, more accurate
decoder, using the burst model already chosen for them.
"""

from __future__ import annotations

import re

import numpy as np

DEFAULT_GAP = 2.0  # wider gaps cost more slow decodes and fix little more: docs/DECODERS.md#recheck


class GapMatcher:
    """The gap of given answers under one error model: `gaps(detection_events, predictions)`.

    Each logical observable becomes an extra detector, so asking for an answer is setting that detector. This needs
    every error that flips an observable to reach a boundary, which holds for surface and repetition codes whose
    observable lies along an edge, as in Stim's generated circuits. It matches without correlations, which picked out
    failures as well as correlated matching did in 40% of the time."""

    def __init__(self, dem):
        import pymatching
        import stim

        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        nd, seen, lines = self.num_detectors, set(), []
        for line in str(dem.flattened()).splitlines():
            if not line.startswith("error"):
                continue
            head, _, targets = line.partition(") ")
            seen.update(int(k) for k in re.findall(r"L(\d+)", targets))
            targets = re.sub(r"L(\d+)", lambda m: f"D{nd + int(m[1])}", targets)
            if any(part.count("D") > 2 for part in targets.split("^")):
                raise ValueError(
                    "recheck= cannot measure how sure matching is on this circuit: some errors flip a logical "
                    "observable without reaching a boundary, or flip two observables at once. Decode every shot "
                    'with the slower decoder instead: BurstAwareDecoder(circuit, decoder="tesseract")'
                )
            lines.append(f"{head}) {targets}")
        lines.append(f"detector D{nd + max(self.num_observables, 1) - 1}")
        self._flippable = sorted(seen)
        self._m = pymatching.Matching(stim.DetectorErrorModel("\n".join(lines)))

    def gaps(self, det: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """How much likelier each answer is than the best different one. Negative if another answer is likelier."""
        det, pred = np.asarray(det, np.uint8), np.asarray(pred, np.uint8).reshape(len(det), -1)
        out = np.full(len(det), np.inf)
        rows = np.nonzero(det.any(1))[0]  # with no detection events there is nothing to doubt
        if not len(rows) or not self._flippable:
            return out
        x = np.concatenate([det[rows], pred[rows]], 1)
        own = self._weights(x)
        for k in self._flippable:
            x[:, self.num_detectors + k] ^= 1
            out[rows] = np.minimum(out[rows], self._weights(x) - own)
            x[:, self.num_detectors + k] ^= 1
        return out

    def _weights(self, x) -> np.ndarray:
        return np.asarray(self._m.decode_batch(x, return_weights=True)[1], float)
