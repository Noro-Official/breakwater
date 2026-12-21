"""Stratified, event-paired bootstrap.

Events are resampled within strata, and every arm of a comparison is evaluated on the same resampled
events, so the pairing is preserved inside each replicate. Stratum weights are drawn from a Dirichlet
posterior on the pool counts. This is exactly the estimator of PACER's 29 October 2026 publication package
(`analyze_precision.py`), kept bit-for-bit so the archived intervals reproduce.

Scope: the interval describes Monte Carlo uncertainty under one frozen burst model. It says nothing about
uncertainty over the physical model; that is reported separately, across the admissible model set.

Within-event uncertainty. The archived method treats each event's estimated failure fraction as exact.
`replicates_binomial` adds the finite-shot noise inside each event: in every replicate, each resampled
event's failure count is redrawn as Binomial(shots, estimated fraction). Arms are redrawn independently,
which ignores any shot-level coupling between arms and so errs wide for paired differences when arms are
positively coupled; `coupling.py` measures that coupling where per-shot records exist. The event resampling
itself (indices and stratum weights) is identical to the archived method, so the two variants differ only
by the within-event term.
"""

from __future__ import annotations

import hashlib

import numpy as np

from breakwater_qec.events import EventBank

PACER_P1_SEED = 20261029
PACER_P1_N_BOOT = 4000


class StratifiedEventBootstrap:
    """Point estimates and bootstrap replicates of stratified population means over an event bank."""

    def __init__(self, bank: EventBank, n_boot: int = PACER_P1_N_BOOT, seed: int = PACER_P1_SEED):
        rng = np.random.default_rng(seed)
        self.seed = seed
        pool = bank.pool_counts.astype(float)
        self.n_boot = n_boot
        self.n_strata = bank.n_strata
        self.pi = pool / pool.sum()
        self.idx = [bank.members(h) for h in range(self.n_strata)]
        # Order of the random draws is part of the archived method: per-stratum indices, then weights.
        self.boot_idx = [ii[rng.integers(0, len(ii), size=(n_boot, len(ii)))] for ii in self.idx]
        self.boot_weights = rng.dirichlet(pool + 1.0, size=n_boot)

    def point(self, values: np.ndarray) -> float:
        """Population-weighted mean of per-event values."""
        return float(sum(self.pi[h] * values[self.idx[h]].mean() for h in range(self.n_strata)))

    def replicates(self, values: np.ndarray) -> np.ndarray:
        """Bootstrap replicates of the population-weighted mean, shape (n_boot,)."""
        return np.asarray(
            sum(self.boot_weights[:, h] * values[self.boot_idx[h]].mean(1) for h in range(self.n_strata))
        )

    def replicates_binomial(self, values: np.ndarray, shots: np.ndarray, key: str) -> np.ndarray:
        """Replicates with within-event binomial resampling (see module docstring).

        `key` names the (arm, decoder, mode, endpoint) series; its random stream is derived from the bootstrap
        seed and the key, so results are reproducible and independent across series.
        """
        digest = hashlib.sha256(f"{self.seed}|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        total = np.zeros(self.n_boot)
        for h in range(self.n_strata):
            idx = self.boot_idx[h]
            n = shots[idx]
            draws = rng.binomial(n, np.clip(values[idx], 0.0, 1.0)) / n
            total = total + self.boot_weights[:, h] * draws.mean(1)
        return total

    def replicates_paired(self, joint: np.ndarray, key: str) -> tuple[np.ndarray, np.ndarray]:
        """Replicates of two decoders' failure rates resampled TOGETHER inside each event.

        `joint` is (n, 4): per event, shots where [both right, only a wrong, only b wrong, both wrong]. Events
        are drawn exactly as in `replicates`; inside each drawn event the four cells are redrawn from one
        multinomial, so the two rates keep the correlation of decoding the same shots. Returns (rate_a,
        rate_b), each with one value per bootstrap replicate.
        """
        digest = hashlib.sha256(f"{self.seed}|paired|{key}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        joint = np.asarray(joint, dtype=np.int64)
        n_shots = joint.sum(1)
        if (n_shots <= 0).any():
            raise ValueError("every event needs a joint table")
        p = joint / n_shots[:, None]
        ta, tb = np.zeros(self.n_boot), np.zeros(self.n_boot)
        for h in range(self.n_strata):
            idx = self.boot_idx[h]
            draws = rng.multinomial(n_shots[idx], p[idx])  # (n_boot, n_h, 4)
            n = n_shots[idx]
            ra = (draws[..., 1] + draws[..., 3]) / n
            rb = (draws[..., 2] + draws[..., 3]) / n
            ta = ta + self.boot_weights[:, h] * ra.mean(1)
            tb = tb + self.boot_weights[:, h] * rb.mean(1)
        return ta, tb


def interval(replicates: np.ndarray, level: float = 0.95) -> list[float]:
    """Percentile interval, ignoring NaN replicates."""
    tail = 100.0 * (1.0 - level) / 2.0
    return [float(v) for v in np.nanpercentile(replicates, [tail, 100.0 - tail])]
