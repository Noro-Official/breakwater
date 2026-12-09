"""Static burst exposure of a placed code.

The burst abstraction is the footprint level of PACER's impact model: an impact at a point on the chip hits
every qubit within `radius_mm`, and hit data qubits are treated as erased (their location is known, their
state is lost). A deterministic grid of impact centres estimates continuous areas without random seeds.

The headline quantity is the uncorrectable area: the chip area (mm^2) where an impact would erase a set of
data qubits that supports a logical operator. No decoder, even one told exactly which qubits were hit, can
correct such an erasure; it is the geometric condition behind an oracle decoder's (PACER's F/FC) failures
in the erasure limit. Multiplied by an impact rate per unit area it gives a rate of uncorrectable bursts.

What the abstraction leaves out, by design: partial hits (PACER's gap-dependent strength), duration and
timing (PACER finds report errors at merge boundaries drive lattice-surgery risk), check-qubit faults, and
the background noise. Check qubits hit are counted, so their exposure is visible, but they do not enter the
correctability test. Logical risk needs circuit-level simulation; this is the static screen that comes first.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .gf2 import rank
from .layout import PlacedCode

PACER_PITCH_MM = 1.15  # pacer_lattice_surgery.PITCH_MM (design_study.pitch_mm)


@dataclass(frozen=True)
class BurstModel:
    radius_mm: float
    pitch_mm: float = PACER_PITCH_MM
    rule: str = "nearest_neighbour"  # see PlacedCode.positions_mm
    cell_mm: float | None = None
    step_mm: float | None = None  # impact-grid spacing; default pitch / 4
    # Finite hardening: a protected qubit keeps protection_factor of the burst's strength. The disc is where
    # strength exceeds exp(-radius / decay_length) of the peak, so a protected qubit is erased only within
    # radius + decay_length * ln(protection_factor). decay_length defaults to radius / 2 (the disc reaches two
    # decay lengths). protection_factor 0 means a protected qubit is never erased (the upper bound).
    protection_factor: float = 0.0
    decay_length_mm: float | None = None
    bounds_mm: tuple[float, float, float, float] | None = None  # xmin, ymin, xmax, ymax

    def __post_init__(self):
        if not 0 <= self.protection_factor <= 1:
            raise ValueError("protection_factor must be in [0, 1]")

    @property
    def step(self) -> float:
        return self.step_mm if self.step_mm is not None else self.pitch_mm / 4.0

    @property
    def protected_radius_mm(self) -> float:
        """Radius within which a protected qubit is still erased (0: never)."""
        if self.protection_factor <= 0:
            return 0.0
        L = self.decay_length_mm if self.decay_length_mm is not None else self.radius_mm / 2
        return max(0.0, self.radius_mm + L * math.log(self.protection_factor))


def erasure_logicals(code: PlacedCode, erased: np.ndarray) -> tuple[int, int]:
    """(kx, kz): independent X- and Z-type logical operators supported on the erased data qubits.

    kx = |S| - rank(Hz[:, S]) - rank(Hx) + rank(Hx[:, not S]), and symmetrically for kz. The erasure is
    correctable exactly when both are zero. The two can differ: on the d = 3 surface code a row of three
    data qubits carries a Z logical and no X logical.
    """
    s = np.zeros(code.n, bool)
    s[np.asarray(erased, int)] = True
    m = int(s.sum())
    if m == 0:
        return 0, 0
    kx = m - rank(code.hz[:, s]) - rank(code.hx) + rank(code.hx[:, ~s])
    kz = m - rank(code.hx[:, s]) - rank(code.hz) + rank(code.hz[:, ~s])
    return kx, kz


def impact_centres(code: PlacedCode, model: BurstModel) -> np.ndarray:
    if model.bounds_mm is None:
        xy = np.vstack(code.positions_mm(model.pitch_mm, model.rule, model.cell_mm))
        lo, hi = xy.min(0) - model.radius_mm, xy.max(0) + model.radius_mm
        gx = np.arange(lo[0], hi[0] + model.step / 2, model.step)
        gy = np.arange(lo[1], hi[1] + model.step / 2, model.step)
    else:
        lo, hi = np.asarray(model.bounds_mm, dtype=float).reshape(2, 2)
        if not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
            raise ValueError("impact bounds must be finite and have positive width and height")
        # Anchor the shared grid at the physical coordinate origin so that refinements in
        # sampling density use a consistent origin even when the layout pool changes.
        start = np.ceil(lo / model.step).astype(int)
        stop = np.floor(hi / model.step).astype(int)
        gx = np.arange(start[0], stop[0] + 1) * model.step
        gy = np.arange(start[1], stop[1] + 1) * model.step
        if not len(gx) or not len(gy):
            raise ValueError("impact bounds contain no points at this grid spacing")
    return np.array(np.meshgrid(gx, gy)).reshape(2, -1).T


@dataclass
class Footprint:
    data: tuple[int, ...]
    xchecks: tuple[int, ...]
    zchecks: tuple[int, ...]
    count: int  # impact-grid points producing exactly this footprint
    kx: int  # X-type logical operators supported on the erased data
    kz: int  # Z-type logical operators supported on the erased data

    @property
    def k(self) -> int:
        """Independent logical operators of either type on the erased data; > 0 means uncorrectable."""
        return self.kx + self.kz


def census(code: PlacedCode, model: BurstModel, protected: frozenset = frozenset()) -> list[Footprint]:
    """Every distinct footprint the burst model can produce, with how many impact points produce it.

    `protected` holds qubit labels ("d3", "x0", "z5") with hardened gaps (PACER's protection). With
    model.protection_factor 0 bursts do not affect them; otherwise they are erased only within
    model.protected_radius_mm. Footprints hitting nothing are included.
    """
    d, x, z = code.positions_mm(model.pitch_mm, model.rule, model.cell_mm)
    c = impact_centres(code, model)
    r2 = model.radius_mm**2
    rp2 = model.protected_radius_mm**2

    def hits(xy, prefix):
        prot = np.array([f"{prefix}{i}" in protected for i in range(len(xy))], bool)
        dist2 = ((c[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
        h = (dist2 <= r2) & ~prot[None, :]
        if rp2 > 0:
            h |= (dist2 <= rp2) & prot[None, :]
        return h

    hd, hx_, hz_ = hits(d, "d"), hits(x, "x"), hits(z, "z")
    groups: dict = {}
    for i in range(len(c)):
        key = (tuple(np.nonzero(hd[i])[0]), tuple(np.nonzero(hx_[i])[0]), tuple(np.nonzero(hz_[i])[0]))
        groups[key] = groups.get(key, 0) + 1
    kcache: dict = {}
    out = []
    for (dd, xx, zz), cnt in groups.items():
        if dd not in kcache:
            kcache[dd] = erasure_logicals(code, np.array(dd, int))
        out.append(Footprint(dd, xx, zz, cnt, *kcache[dd]))
    return out


@dataclass
class ExposureProfile:
    code: str
    radius_mm: float
    radius_in_pitches: float
    impact_area_mm2: float
    uncorrectable_area_mm2: float
    x_uncorrectable_area_mm2: float
    z_uncorrectable_area_mm2: float
    hit_area_mm2: float
    mean_data_hit: float
    mean_check_hit: float
    max_data_hit: int
    max_k: int
    mean_tanner_components: float

    def as_dict(self) -> dict:
        return asdict(self)


def _components(code: PlacedCode, fp: Footprint) -> int:
    """Connected components of the hit qubits in the Tanner graph (data-check adjacency)."""
    nodes = [("d", i) for i in fp.data] + [("x", i) for i in fp.xchecks] + [("z", i) for i in fp.zchecks]
    if not nodes:
        return 0
    parent = {v: v for v in nodes}

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    dset = set(fp.data)
    for kind, h, idx in (("x", code.hx, fp.xchecks), ("z", code.hz, fp.zchecks)):
        for j in idx:
            for q in np.nonzero(h[j])[0]:
                if q in dset:
                    parent[find((kind, j))] = find(("d", int(q)))
    return len({find(v) for v in nodes})


def exposure_profile(
    code: PlacedCode, model: BurstModel, protected: frozenset = frozenset()
) -> ExposureProfile:
    fps = census(code, model, protected)
    a = model.step**2
    total = sum(f.count for f in fps)
    hit = [f for f in fps if f.data or f.xchecks or f.zchecks]
    nh = sum(f.count for f in hit)
    return ExposureProfile(
        code.name,
        model.radius_mm,
        model.radius_mm / model.pitch_mm,
        total * a,
        sum(f.count for f in fps if f.k > 0) * a,
        sum(f.count for f in fps if f.kx > 0) * a,
        sum(f.count for f in fps if f.kz > 0) * a,
        nh * a,
        sum(len(f.data) * f.count for f in hit) / max(nh, 1),
        sum((len(f.xchecks) + len(f.zchecks)) * f.count for f in hit) / max(nh, 1),
        max((len(f.data) for f in fps), default=0),
        max((f.k for f in fps), default=0),
        sum(_components(code, f) * f.count for f in hit) / max(nh, 1),
    )
