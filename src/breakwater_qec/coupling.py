"""Measured shot-level coupling between arms, from per-shot failure records.

Every arm of a PACER comparison reuses the event's trajectory seed. Whether that couples individual shots
depends on whether the arms consume random numbers identically, which a shared seed does not guarantee.
This module measures it instead of assuming it, using per-shot failure bits (available for the d = 13
population study).

For a pair of series observed on the same shots (same event and mode), it pools a 2x2 table of per-shot
failures over all tasks and reports:

* joint failures observed versus expected if shots were independent within each task
  (sum over tasks of shots * p_a * p_b), and their ratio (1 = no coupling);
* the pooled phi coefficient of the per-shot failure indicators, after removing between-task differences
  in failure rate (failures are centred within each task), so that the event mix does not masquerade as
  shot coupling.

Interpretation for the bootstrap: if layouts are uncoupled (ratio about 1), independent within-event
resampling per arm is correct for layout contrasts. If two decoders read the same sampled shots, they are
strongly coupled, and independent resampling overstates the uncertainty of their paired difference.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Coupling:
    label: str
    tasks: int
    shots: int
    joint_observed: int
    joint_expected_if_independent: float
    ratio: float
    phi_within_task: float


def _load_bits(export: Path, decoders: tuple[str, ...]) -> dict[tuple[int, str, str, str], np.ndarray]:
    """{(event, layout, mode, decoder): per-shot any-output failure indicator}."""
    with open(export / "histograms.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    bits = np.load(export / "failure_bits.npy")
    out = {}
    for i, r in enumerate(rows):
        shots = sum(int(r[f"D0C_h{k}"]) for k in range(4))
        b = np.unpackbits(bits[i])[: shots * 2 * len(decoders)].reshape(shots, len(decoders), 2)
        for j, d in enumerate(decoders):
            out[(int(r["event"]), r["layout"], r["mode"], d)] = np.asarray(b[:, j, :].any(axis=1), dtype=bool)
    return out


def measure(pairs: list[tuple[np.ndarray, np.ndarray]], label: str) -> Coupling:
    n11 = 0
    expected = 0.0
    shots = 0
    num = den_a = den_b = 0.0
    for a, b in pairs:
        n = len(a)
        pa, pb = a.mean(), b.mean()
        n11 += int((a & b).sum())
        expected += n * pa * pb
        shots += n
        ca, cb = a - pa, b - pb
        num += float((ca * cb).sum())
        den_a += float((ca * ca).sum())
        den_b += float((cb * cb).sum())
    phi = num / np.sqrt(den_a * den_b) if den_a > 0 and den_b > 0 else float("nan")
    return Coupling(
        label, len(pairs), shots, n11, expected, n11 / expected if expected > 0 else float("nan"), float(phi)
    )


def population_coupling(
    export: str | Path, layouts=("deep", "typed_K7"), decoders=("D0C", "FC_comp")
) -> list[Coupling]:
    """Coupling between layouts (same decoder) and between decoders (same layout) in the d = 13 study."""
    export = Path(export)
    s = _load_bits(export, decoders)
    events = sorted({k[0] for k in s})
    modes = sorted({k[2] for k in s})
    out = []
    for d in decoders:
        pairs = [(s[(e, layouts[0], m, d)], s[(e, layouts[1], m, d)]) for e in events for m in modes]
        out.append(measure(pairs, f"layouts {layouts[0]} vs {layouts[1]}, decoder {d}"))
    for lay in layouts:
        pairs = [(s[(e, lay, m, decoders[0])], s[(e, lay, m, decoders[1])]) for e in events for m in modes]
        out.append(measure(pairs, f"decoders {decoders[0]} vs {decoders[1]}, layout {lay}"))
    return out


def to_rows(results: list[Coupling]) -> list[dict]:
    return [asdict(r) for r in results]
