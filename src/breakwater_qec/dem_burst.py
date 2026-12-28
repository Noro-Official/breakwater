"""Bursts on a detector error model alone, when the circuit is not available.

A detector error model does not record which qubit or gate each error came from, so this is an
approximation. Each error is placed at the mean position of its detectors and the time of its earliest one,
and sorted by shape:

* its detectors share one round: a data-qubit error;
* its detectors share one position but not one round: a measurement or ancilla error;
* anything else: a mid-circuit gate error, which is left as it is. So `Burst.through_round` has no effect here.

Per detector and round, the burst adds p_depol + p_phase of data-qubit error (`data_per_detector` qubits,
1 for surface codes) and 2/3 p_depol + p_meas of measurement error, both weakened with distance and time.
Within each shape the extra probability is shared in proportion to the errors' background probabilities.

Use the circuit when you have it (`burst_reweight.BurstModel`). docs/DECODERS.md compares the two.
"""

from __future__ import annotations

import math

import numpy as np

from .burst_reweight import BurstModel, _symptom
from .stim_burst import Burst, detector_time


class DemBurstModel(BurstModel):
    """`BurstModel`'s interface for a `stim.DetectorErrorModel` whose detectors have (x, y, ..., t)
    coordinates (a repetition code's (x, t) also works)."""

    def __init__(self, dem, data_per_detector: float = 1.0, on_unmatchable: str = "raise"):
        self.dem = dem
        self.circuit = None
        self.on_unmatchable = on_unmatchable
        self.unsupported_measurements = []
        self.num_detectors, self.num_observables = dem.num_detectors, dem.num_observables
        coords = dem.get_detector_coordinates()
        short = [d for d in range(self.num_detectors) if len(coords.get(d, ())) < 2]
        if short:
            raise ValueError(
                f"{len(short)} detectors (first: D{short[0]}) have no (x, ..., t) coordinates; a burst "
                "needs to know where and when each detector is"
            )
        self._xyt = np.array(
            [
                [coords[d][0], coords[d][1] if len(coords[d]) > 2 else 0.0, detector_time(coords[d])]
                for d in range(self.num_detectors)
            ],
            float,
        ).reshape(-1, 3)
        index: dict[tuple, int] = {}
        full_: list[tuple] = []
        comps_: list[tuple] = []
        log_: dict[int, float] = {}
        for inst in dem.flattened():
            if inst.type != "error":
                continue
            parts: list[list] = []
            cur: list = []
            for t in inst.targets_copy():
                if t.is_separator():
                    parts.append(cur)
                    cur = []
                else:
                    cur.append(t)
            parts.append(cur)
            full = _symptom([t for pt in parts for t in pt])
            comps = tuple(_symptom(pt) for pt in parts)
            u = index.setdefault((full, comps), len(full_))
            if u == len(full_):
                full_.append(full)
                comps_.append(comps)
            log_[u] = log_.get(u, 0.0) + math.log1p(-2 * min(inst.args_copy()[0], 0.5 - 1e-15))
        self._assemble(full_, comps_, log_)
        self._where = np.array(
            [
                [*self._xyt[list(d), :2].mean(0), self._xyt[list(d), 2].min()] if d else [np.nan] * 3
                for d, _ in full_
            ],
            float,
        ).reshape(-1, 3)
        self._t0 = float(self._xyt[:, 2].min()) if self.num_detectors else 0.0
        p0 = (1 - np.exp(self.quiet_log)) / 2
        shape = np.array([self._shape(d) for d, _ in full_], int)
        self._share = []  # each error's background share within its shape, per detector
        for k in (0, 1):
            w = np.where(shape == k, p0, 0.0)
            self._share.append(w * self.num_detectors / w.sum() if w.sum() > 0 else w)
        self.data_per_detector = data_per_detector

    def _shape(self, dets) -> int:
        """0: one round (data error); 1: one position, several rounds (measurement error); 2: other."""
        at = self._xyt[list(dets)]
        if not len(at) or np.ptp(at[:, 2]) == 0:
            return 0 if len(at) else 2
        return 1 if (np.ptp(at[:, :2], axis=0) == 0).all() else 2

    def symptom_log(self, burst: Burst | None) -> np.ndarray:
        if burst is None:
            return self.quiet_log.copy()
        if burst.protected:
            raise ValueError("protected qubits need the circuit; a detector error model has no qubits")
        dt = self._where[:, 2] - self._t0 - burst.onset
        live = np.isfinite(dt) & (dt >= 0) & (dt < burst.duration)
        t = np.where(live, dt, 0.0)
        L = (
            burst.length
            if burst.length_final is None
            else burst.length_final - (burst.length_final - burst.length) * np.exp(-t / burst.spread_tau)
        )
        r = np.hypot(self._where[:, 0] - burst.x, self._where[:, 1] - burst.y)
        space = np.where(live, np.exp(-np.where(live, r, 0.0) / L), 0.0)
        tau_ph = burst.tau if burst.tau_phase is None else burst.tau_phase
        relax, phase = np.exp(-t / burst.tau), np.exp(-t / tau_ph)
        data = self.data_per_detector * (burst.p_depol * relax + burst.p_phase * phase)
        meas = (2 / 3 * burst.p_depol + burst.p_meas) * relax
        p = np.clip(space * (data * self._share[0] + meas * self._share[1]), 0, 0.5 - 1e-12)
        return self.quiet_log + np.log1p(-2 * p)

    def location_probabilities(self, burst: Burst):
        raise NotImplementedError("a detector error model has no circuit locations")

    def sample_quiet(self, shots: int, seed: int) -> np.ndarray:
        return self.dem.compile_sampler(seed=seed).sample(shots)[0]

    def positions(self) -> np.ndarray:
        return self._xyt[:, :2]

    def rounds(self) -> int:
        return int(self._xyt[:, 2].max() - self._xyt[:, 2].min()) + 1
