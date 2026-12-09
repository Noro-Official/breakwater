"""A deployable burst-aware decoder for the open model: estimate the burst from the syndrome, then match.

Information set: ESTIMATED_EVENT. The decoder knows the circuit, the background noise, the protection layout
and the burst model's form and nominal strengths (all fixed at design time). It never sees the realised
impact position or onset.

Construction, once per (layout, basis):

* a grid of candidate bursts: impact centres on a square grid over the impact box (spacing = the burst
  length) times onset windows (spacing = the burst decay time);
* for every candidate, the detector error model of the circuit with that burst, its matcher, and each
  detector's firing probability q_c (exact for independent error mechanisms: q = (1 - prod(1 - 2 p)) / 2
  over the mechanisms that flip the detector); the same for the quiet model, q_0.

Per shot with detection events x: the log-likelihood ratio of each candidate against the quiet model under
the independent-detector approximation,

    LLR_c(x) = sum_i x_i log(q_ci / q_0i) + (1 - x_i) log((1 - q_ci) / (1 - q_0i)),

computed for a whole batch as one matrix product. The shot is decoded with the matcher of the best
candidate when its LLR exceeds a threshold, otherwise with the quiet model's matcher (D0). The threshold is
calibrated on simulated quiet shots (the quiet model only, so the decoder stays deployable): it is the
(1 - quiet_switch_rate) quantile of the best candidate's LLR on quiet shots, so E departs from D0 on at most
that fraction of burst-free shots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .noise import add_noise


def firing_probabilities(dem, n_det: int) -> np.ndarray:
    """Per-detector probability of firing, from the error mechanisms of a detector error model."""
    acc = np.zeros(n_det)
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = min(float(inst.args_copy()[0]), 0.5 - 1e-12)
        dets = {t.val for t in inst.targets_copy() if t.is_relative_detector_id()}
        if not dets:
            continue
        lg = math.log1p(-2.0 * p)
        for d in dets:  # a mechanism listed with a detector twice would cancel; stim never does
            acc[d] += lg
    return np.clip((1.0 - np.exp(acc)) / 2.0, 1e-12, 0.5 - 1e-12)


@dataclass
class Candidate:
    x_mm: float
    y_mm: float
    onset: int


def candidate_grid(
    experiment, spacing_mm: float | None = None, onset_step: int | None = None
) -> list[Candidate]:
    from .experiment import impact_box

    b = experiment.burst
    lo, hi = impact_box(experiment.op, b.pitch_mm, 1.15)
    s = spacing_mm or b.length_mm
    xs = np.arange(lo[0] + s / 2, hi[0], s)
    ys = np.arange(lo[1] + s / 2, hi[1], s)
    last = max(m.rounds[1] for m in experiment.op.merges)
    step = onset_step or max(1, int(round(b.tau_rounds)))
    return [Candidate(float(x), float(y), int(t)) for t in range(0, last, step) for x in xs for y in ys]


class EstimatedEventDecoder:
    name = "E"

    def __init__(
        self,
        experiment,
        arm: str,
        basis: str,
        candidates: list[Candidate] | None = None,
        threshold: float | None = None,
        quiet_switch_rate: float = 0.02,
        calibration_shots: int = 20000,
        seed: int = 1,
    ):
        import pymatching

        self.threshold = threshold
        ex = experiment
        co = ex.compiled[basis]
        quiet = add_noise(co, ex.p).detector_error_model(
            decompose_errors=True, ignore_decomposition_failures=True
        )
        n = quiet.num_detectors
        q0 = firing_probabilities(quiet, n)
        self.d0 = ex.d0(basis)
        self.candidates = candidates if candidates is not None else candidate_grid(ex)
        W, c0, self.matchers = [], [], []
        for c in self.candidates:
            b = replace(
                ex.burst,
                x_mm=c.x_mm,
                y_mm=c.y_mm,
                onset=c.onset,
                protected=ex.layouts[arm],
                data_sites=ex.data_sites,
            )
            dem = add_noise(co, ex.p, b).detector_error_model(
                decompose_errors=True, ignore_decomposition_failures=True
            )
            q = firing_probabilities(dem, n)
            W.append(np.log(q / q0) - np.log((1 - q) / (1 - q0)))
            c0.append(float(np.log((1 - q) / (1 - q0)).sum()))
            self.matchers.append(pymatching.Matching.from_detector_error_model(dem))
        self.W = np.array(W).T  # detectors x candidates
        self.c0 = np.array(c0)
        if threshold is None:
            det = add_noise(co, ex.p).compile_detector_sampler(seed=seed).sample(calibration_shots)
            threshold = float(np.quantile(self.scores(det).max(1), 1.0 - quiet_switch_rate))
        self.threshold = threshold

    def scores(self, det: np.ndarray) -> np.ndarray:
        return det.astype(np.float64) @ self.W + self.c0

    def decode_batch(self, det: np.ndarray) -> np.ndarray:
        s = self.scores(det)
        best = s.argmax(1)
        use = s[np.arange(len(det)), best] > self.threshold
        pred = self.d0.decode_batch(det).copy()
        for k in np.unique(best[use]):
            rows = np.nonzero(use & (best == k))[0]
            pred[rows] = self.matchers[k].decode_batch(det[rows])
        self.last_choice = np.where(use, best, -1)
        return pred

    def locate(self, det: np.ndarray) -> list[Candidate | None]:
        s = self.scores(det)
        best = s.argmax(1)
        return [self.candidates[k] if s[i, k] > self.threshold else None for i, k in enumerate(best)]
