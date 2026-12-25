"""Recovering a lost joint parity: keep measuring it, or separate and merge again.

PACER V48 erases every report of the ZZ merge's new checks and asks what brings the parity back. Waiting does
not, at any distance. More joint rounds do, whether they continue the same merge or come from a second one, as
long as they happen before the XX merge starts. `erasure_test` repeats that on Breakwater's own circuits.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from breakwater_qec.hold.sweep import with_report_flips


@dataclass(frozen=True)
class Erasure:
    """Failures of the second Z output after `rounds` added rounds of one kind."""

    way: str  # "wait", "hold", "again" or "again, linked"
    rounds: int
    shots: int
    failures: int

    @property
    def rate(self) -> float:
        return self.failures / self.shots


def erasure_test(
    d: int = 9,
    rounds: Sequence[int] = (1, 2, 3, 4, 6),
    *,
    wait: int = 10,
    p: float = 1e-3,
    shots: int = 20000,
    seed: int = 2026122401,
) -> list[Erasure]:
    """Erase the first ZZ merge's reports, then try to recover the parity in several ways (Z preparation).

    "wait": the patches stay separate for `wait` rounds. "hold": the merge runs for r more rounds and the
    decoder knows which reports were erased. "again": the patches separate for `wait` rounds and merge for r
    rounds, and only the second merge is used. "again, linked": as before, but the decoder also has the detector
    that compares the two merges, and knows the first was erased. Background noise p is on everywhere."""
    import pymatching  # noqa: PLC0415

    from breakwater_qec import operations as ops  # noqa: PLC0415
    from breakwater_qec.open_model.compile import compile_operation  # noqa: PLC0415
    from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

    base = {"pre": d + 1, "post": d}
    todo = [("wait", wait, {"gap": wait}, True)]
    for r in rounds:
        todo.append(("hold", r, {"gap": 0, "hold": r}, True))
        todo.append(("again", r, {"gap": wait, "merge_again": r}, False))
        todo.append(("again, linked", r, {"gap": wait, "merge_again": r}, True))
    out = []
    for k, (way, r, kw, link) in enumerate(todo):
        op = ops.cnot(d, **base, **kw)
        co = compile_operation(op, "Z", prep={"A": "X"}, measure={"A": "Z"}, link_merges=link)
        noisy = with_report_flips(
            add_noise(co, p), co.ancilla_records, op, lambda t: np.where(t < d, 0.5, 0.0)
        )
        dem = noisy.detector_error_model(decompose_errors=True)
        m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
        det, obs = noisy.compile_detector_sampler(seed=seed + k).sample(shots, separate_observables=True)
        wrong = m.decode_batch(det, enable_correlations=True) != obs
        out.append(Erasure(way, r, shots, int(wrong[:, 1].sum())))
    return out


def table(results: list[Erasure]) -> str:
    """The results as a Markdown table, one row per number of added rounds."""
    ways = ["hold", "again", "again, linked"]
    waits = [r for r in results if r.way == "wait"]
    lines = [f"Waiting {r.rounds} separate rounds: {r.rate:.1%} of {r.shots} shots fail." for r in waits]
    lines += ["", "| new joint rounds | hold | merge again | merge again, linked |", "|---:|---:|---:|---:|"]
    for n in sorted({r.rounds for r in results if r.way != "wait"}):
        by = {r.way: r for r in results if r.rounds == n}
        lines.append(f"| {n} | " + " | ".join(f"{by[w].rate:.3%}" for w in ways) + " |")
    return "\n".join(lines)


def to_dicts(results: list[Erasure]) -> list[dict]:
    return [{**asdict(r), "rate": r.rate} for r in results]
