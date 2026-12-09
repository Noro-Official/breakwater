"""Impact-event banks: the statistical unit of every Breakwater comparison."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EventBank:
    """A stratified sample of impact events.

    Attributes:
        stratum: Stratum index of each event, shape (n,).
        pool_counts: Size of each stratum in the source pool; population weights are proportional to it.
        sha256: Digest of the file the bank was read from, so every result can name its events.
        fields: All other per-event arrays (impact position, energy, onset, dose, ...), unchanged.
    """

    stratum: np.ndarray
    pool_counts: np.ndarray
    sha256: str
    fields: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return int(self.stratum.shape[0])

    @property
    def n_strata(self) -> int:
        return int(self.pool_counts.shape[0])

    @property
    def weights(self) -> np.ndarray:
        """Population weight of each stratum."""
        pool = self.pool_counts.astype(float)
        return pool / pool.sum()

    def members(self, h: int) -> np.ndarray:
        """Indices of the events in stratum `h`."""
        return np.nonzero(self.stratum == h)[0]

    @classmethod
    def from_npz(cls, path: str | Path) -> EventBank:
        """Reads a PACER event bank (`events_*.npz`)."""
        path = Path(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        stratum = arrays.pop("stratum")
        pool_counts = arrays.pop("pool_counts")
        if stratum.min() < 0 or stratum.max() >= len(pool_counts):
            raise ValueError(f"{path.name}: stratum index outside 0..{len(pool_counts) - 1}")
        return cls(stratum=stratum, pool_counts=pool_counts, sha256=digest, fields=arrays)
