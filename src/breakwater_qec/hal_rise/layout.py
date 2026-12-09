"""`PlacedCode`: a CSS code with a physical position for every qubit.

The format is deliberately small and HAL-independent: data and check qubits with positions, the parity-check
matrices Hx and Hz (rows are checks, columns data qubits), and optional hardware metrics and provenance from
whatever produced the layout. Positions are in the producer's units (HAL grid cells, lattice coordinates);
`positions_mm` converts them by a declared rule.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlacedCode:
    name: str
    hx: np.ndarray  # (mx, n) over GF(2)
    hz: np.ndarray  # (mz, n)
    data_xy: np.ndarray  # (n, 2)
    xcheck_xy: np.ndarray  # (mx, 2)
    zcheck_xy: np.ndarray  # (mz, 2)
    hardware: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.hx = np.asarray(self.hx, dtype=np.uint8) % 2
        self.hz = np.asarray(self.hz, dtype=np.uint8) % 2
        self.data_xy = np.asarray(self.data_xy, float).reshape(-1, 2)
        self.xcheck_xy = np.asarray(self.xcheck_xy, float).reshape(-1, 2)
        self.zcheck_xy = np.asarray(self.zcheck_xy, float).reshape(-1, 2)
        n = self.hx.shape[1]
        if self.hz.shape[1] != n or len(self.data_xy) != n:
            raise ValueError("Hx, Hz and data positions disagree on the number of data qubits")
        if len(self.xcheck_xy) != self.hx.shape[0] or len(self.zcheck_xy) != self.hz.shape[0]:
            raise ValueError("check positions disagree with the number of rows of Hx or Hz")
        if ((self.hx.astype(int) @ self.hz.T.astype(int)) % 2).any():
            raise ValueError("Hx and Hz do not commute")
        if n == 0:
            raise ValueError("a code needs at least one data qubit")
        for label, h in (("Hx", self.hx), ("Hz", self.hz)):
            empty = np.nonzero(h.sum(1) == 0)[0]
            if len(empty):
                raise ValueError(f"{label} rows {empty[:5].tolist()} have empty support")
        xy = self.all_xy()
        if not np.isfinite(xy).all():
            raise ValueError("qubit positions must be finite numbers")
        uniq, counts = np.unique(np.round(xy, 9), axis=0, return_counts=True)
        if (counts > 1).any():
            raise ValueError(
                f"{int((counts > 1).sum())} positions hold more than one qubit, e.g. {uniq[counts > 1][0].tolist()}"
            )

    @property
    def n(self) -> int:
        return self.hx.shape[1]

    @property
    def k(self) -> int:
        from .gf2 import rank

        return self.n - rank(self.hx) - rank(self.hz)

    def all_xy(self) -> np.ndarray:
        return np.vstack([self.data_xy, self.xcheck_xy, self.zcheck_xy])

    def nearest_neighbour_spacing(self) -> float:
        """Median distance from each qubit to its nearest other qubit, in the layout's own units."""
        xy = self.all_xy()
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        return float(np.median(d.min(1)))

    def positions_mm(self, pitch_mm: float, rule: str = "nearest_neighbour", cell_mm: float | None = None):
        """(data, xcheck, zcheck) positions in mm.

        rule "nearest_neighbour": scale so the median nearest-neighbour spacing equals `pitch_mm` (layouts
        compared at equal qubit pitch; PACER uses 1.15 mm). rule "cell": one layout unit is `cell_mm`
        (layouts compared at equal wiring pitch, so sparser layouts occupy more chip area).
        """
        if not (math.isfinite(pitch_mm) and pitch_mm > 0):
            raise ValueError(f"pitch_mm must be positive, got {pitch_mm!r}")
        if rule == "nearest_neighbour":
            nn = self.nearest_neighbour_spacing()
            if not (nn > 0 and math.isfinite(nn)):
                raise ValueError("the layout has no positive nearest-neighbour spacing to scale by")
            s = pitch_mm / nn
        elif rule == "cell":
            if cell_mm is None or not (math.isfinite(cell_mm) and cell_mm > 0):
                raise ValueError("rule 'cell' needs a positive cell_mm")
            s = cell_mm
        else:
            raise ValueError(f"unknown rule {rule!r}")
        return self.data_xy * s, self.xcheck_xy * s, self.zcheck_xy * s

    def to_json(self) -> str:
        return json.dumps(
            {
                "format": "breakwater.placed_code/1",
                "name": self.name,
                "hx": [np.nonzero(r)[0].tolist() for r in self.hx],
                "hz": [np.nonzero(r)[0].tolist() for r in self.hz],
                "n": self.n,
                "data_xy": self.data_xy.tolist(),
                "xcheck_xy": self.xcheck_xy.tolist(),
                "zcheck_xy": self.zcheck_xy.tolist(),
                "hardware": self.hardware,
                "provenance": self.provenance,
            }
        )

    @classmethod
    def from_json(cls, text: str) -> PlacedCode:
        j = json.loads(text)
        if j.get("format") != "breakwater.placed_code/1":
            raise ValueError("not a breakwater.placed_code/1 file")

        n = j.get("n")
        if not (isinstance(n, int) and n > 0):
            raise ValueError(f"'n' must be a positive integer, got {n!r}")

        def mat(rows):
            m = np.zeros((len(rows), n), np.uint8)
            for i, r in enumerate(rows):
                if not all(isinstance(q, int) and 0 <= q < n for q in r):
                    raise ValueError(f"check row {i} has indices outside 0..{n - 1} or non-integers: {r[:8]}")
                if len(set(r)) != len(r):
                    raise ValueError(f"check row {i} repeats a qubit index")
                m[i, r] = 1
            return m

        return cls(
            j["name"],
            mat(j["hx"]),
            mat(j["hz"]),
            np.asarray(j["data_xy"], float),
            np.asarray(j["xcheck_xy"], float),
            np.asarray(j["zcheck_xy"], float),
            j.get("hardware", {}),
            j.get("provenance", {}),
        )


def surface_code(d: int) -> PlacedCode:
    """Rotated surface code on its native square lattice, from the same geometry as PACER's patches
    (`operations.rect_plaquettes`): data at odd coordinates, checks at plaquette centres."""
    from ..operations import rect_plaquettes

    hi = 2 * d - 1
    data = [(x, y) for y in range(1, hi + 1, 2) for x in range(1, hi + 1, 2)]
    col = {c: i for i, c in enumerate(data)}
    pl = sorted(rect_plaquettes(1, hi, 1, hi).items(), key=lambda kv: (kv[0][1], kv[0][0]))
    rows: dict[str, list[np.ndarray]] = {"X": [], "Z": []}
    xy: dict[str, list[tuple[int, int]]] = {"X": [], "Z": []}
    for c, (t, sup) in pl:
        r = np.zeros(len(data), np.uint8)
        r[[col[s] for s in sup]] = 1
        rows[t].append(r)
        xy[t].append(c)
    return PlacedCode(
        f"surface_d{d}",
        np.array(rows["X"]),
        np.array(rows["Z"]),
        np.array(data),
        np.array(xy["X"]),
        np.array(xy["Z"]),
        provenance={"builder": "breakwater native rotated surface code", "distance": d},
    )
