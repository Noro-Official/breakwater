"""Hold-length sweeps on the open-model CNOT: does a short hold already capture the gain?

PACER V14 compares, at equal start time of the XX merge, the standard CNOT (A), the ZZ merge held for h extra
rounds (B) and the patches split and waiting h rounds (C). Its studies fixed h = 50. The isolated-track
theory (`breakwater_qec.theory.planner`) predicts how many ZZ reports the seam needs: under V14's synthetic
report channel T6, q(t) = 0.16 exp(-(t + 2)/30), 16 reports give parity risk 1e-3 and 26 give 1e-6 at
d = 9, nearly independent of d. So h = 10-20 should capture most of the readout part of the B/C gain.

`sweep(d, holds)` runs A once and B, C at every hold on the open model with SI1000-like background p, the
report channel applied only to the newly activated ZZ seam tracks (as V14's T6 experiment does), and
correlated matching built from the background-only error model. It reports block failures and failures of
each tracked observable, the isolated-model floor for C, and the theory's required hold. A burst
(`open_model.noise.Burst`) can be added instead of, or with, the report channel.

This is an independent implementation of the protocol, not V14's simulator: numbers are comparable in kind,
not to the shot. To repeat it inside V14's own pipeline, use the released simulator (`hold rerun`) once it
accepts a hold length.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np


def t6(t):
    """PACER V14's synthetic report channel T6.

    Parameters
    ----------
    t : array_like
        Rounds since the start of the ZZ merge.

    Returns
    -------
    numpy.ndarray
        Report flip probability q(t) = 0.16 exp(-(t + 2)/30).
    """
    return 0.16 * np.exp(-(np.asarray(t, float) + 2) / 30)


def arms(d: int, hold: int) -> dict:
    """The open-model CNOTs of V14's equal-duration comparison.

    Parameters
    ----------
    d : int
        Code distance.
    hold : int
        Extra rounds before the XX merge starts; 0 returns the standard CNOT only.

    Returns
    -------
    dict
        ``{"A": standard}``, plus ``"B"`` (ZZ merge held for `hold` rounds) and ``"C"`` (patches split and
        waiting `hold` rounds) when `hold` > 0. B and C start their XX merge in the same round.
    """
    from breakwater_qec import operations as ops  # noqa: PLC0415

    base = dict(pre=d + 1, post=d)
    out = {"A": ops.cnot(d, gap=0, **base)}
    if hold:
        out["B"] = ops.cnot(d, gap=0, hold=hold, **base)
        out["C"] = ops.cnot(d, gap=hold, **base)
    return out


def seam_tracks(op) -> list[int]:
    """The new report tracks of a CNOT's ZZ merge.

    Parameters
    ----------
    op : Operation
        An open-model CNOT from `breakwater_qec.operations.cnot`.

    Returns
    -------
    list of int
        Seam ancillas whose checks exist only during the ZZ merge and measure the merged type (d + 1 of them
        for the open-model CNOT).
    """
    zz = op.tables[op.merges[0].table]
    return [
        q for q in op.sites if op.region[q] == "seam" and q in zz and zz[q][0] == op.merges[0].measured_type
    ]


def with_report_flips(circuit, ancilla_records, op, q: Callable[[np.ndarray], np.ndarray]):
    """Add a recovering report channel to the new ZZ seam tracks.

    Each report of a new seam track is flipped with probability q(t), t the round counted from the start of
    the ZZ merge. Only those reports change; the flip is applied right before the measurement.

    Parameters
    ----------
    circuit : stim.Circuit
        The compiled (and possibly noisy) circuit.
    ancilla_records : list of dict
        Per-measurement records of the compiled operation (``site``, ``round``, ``rec``), as
        ``CompiledOperation.ancilla_records`` gives them.
    op : Operation
        The CNOT the circuit was compiled from.
    q : callable
        Maps an array of rounds to report flip probabilities, for example `t6`.

    Returns
    -------
    stim.Circuit
        A new circuit with the flips inserted.
    """
    import stim  # noqa: PLC0415

    start, stop = op.merges[0].rounds
    tracks = set(seam_tracks(op))
    flip: dict[int, float] = {}
    for rec in ancilla_records:
        if rec["site"] in tracks and start <= rec["round"] < stop:
            flip[rec["rec"]] = float(q(np.array([rec["round"] - start]))[0])
    out = stim.Circuit()
    k = 0
    for inst in circuit.flattened():
        c1 = stim.Circuit()
        c1.append(inst)
        n = c1.num_measurements
        if n and inst.name in ("M", "MR", "MZ", "MRZ", "MX", "MRX"):
            pauli = "X" if inst.name in ("M", "MR", "MZ", "MRZ") else "Z"
            groups: dict[float, list[int]] = {}
            for j, t in enumerate(inst.targets_copy()):
                p = flip.get(k + j)
                if p:
                    groups.setdefault(round(p, 12), []).append(t.value)
            for p, qs in groups.items():
                out.append(f"{pauli}_ERROR", qs, p)
        out.append(inst)
        k += n
    return out


@dataclass
class ArmResult:
    """Failures of one arm: block failures (any observable wrong) and failures per observable."""

    shots: int
    block_failures: int
    observable_failures: list[int]


@dataclass
class SweepResult:
    """Result of `sweep`: the standard arm, the held and waiting arms by hold, and the theory's numbers."""

    distance: int
    basis: str
    p: float
    shots: int
    standard: ArmResult
    held: dict = field(default_factory=dict)  # hold -> ArmResult
    wait: dict = field(default_factory=dict)
    floor_wait: float | None = None  # isolated-model optimal risk of the second observable after a split
    required: dict = field(default_factory=dict)  # eps -> reports the theory says the seam needs

    def table(self) -> str:
        """The result as a plain-text table, with the theory's floor and required hold."""
        lines = [
            f"d = {self.distance}, basis {self.basis}, p = {self.p:g}, {self.shots} shots per arm",
            f"standard A: block {self.standard.block_failures}, per observable {self.standard.observable_failures}",
            "hold  held B block  [per obs]        wait C block  [per obs]        B/C",
        ]
        for h in sorted(self.held):
            b, c = self.held[h], self.wait[h]
            ratio = b.block_failures / c.block_failures if c.block_failures else float("nan")
            lines.append(
                f"{h:>4}  {b.block_failures:>12}  {b.observable_failures!s:<15}  {c.block_failures:>12}  "
                f"{c.observable_failures!s:<15}  {ratio:.3g}"
            )
        if self.floor_wait is not None:
            lines.append(
                f"isolated-model floor for C's report channel (any detector-only decoder): {self.floor_wait:.4%}"
            )
        for eps, n in sorted(self.required.items(), reverse=True):
            lines.append(f"theory: {n} ZZ reports for risk {eps:g} (standard merge has {self.distance})")
        return "\n".join(lines)


def sweep(
    d: int,
    holds: Sequence[int] = (10, 20, 30, 50),
    *,
    p: float = 1e-3,
    shots: int = 4096,
    basis: str = "Z",
    report_channel: Callable | None = t6,
    burst=None,
    correlated: bool = True,
    seed: int = 2026121501,
) -> SweepResult:
    """Compare standard, held and split-and-wait CNOTs at several hold lengths.

    Runs A once, and B and C at every hold, each with its own fixed sampler seed (``seed + k``), and adds
    the isolated-track theory's floor for C and its required hold.

    Parameters
    ----------
    d : int
        Code distance.
    holds : sequence of int, optional
        Extra rounds to test (default 10, 20, 30, 50).
    p : float, optional
        SI1000-like background error strength (default 1e-3).
    shots : int, optional
        Shots per arm (default 4096).
    basis : {"Z", "X"}, optional
        Basis of the compiled operation (default "Z").
    report_channel : callable or None, optional
        Report flip probability q(t) on the new ZZ seam tracks (default `t6`); None for background only.
    burst : open_model.noise.Burst, optional
        A burst to add to the true noise.
    correlated : bool, optional
        Decode with correlated matching (default True) on the background-only error model.
    seed : int, optional
        Base sampler seed (default 2026121501). Arm k samples with ``seed + k``: A is 0, and hold number i
        (0-based) uses ``1 + 2 i`` for B and ``2 + 2 i`` for C.

    Returns
    -------
    SweepResult
    """
    import pymatching  # noqa: PLC0415

    from breakwater_qec.matchability import dropped_probability, report  # noqa: PLC0415
    from breakwater_qec.open_model.compile import compile_operation  # noqa: PLC0415
    from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

    prep, measure = {"A": "X"}, {"A": "Z"}

    def run(op, k: int) -> ArmResult:
        co = compile_operation(op, basis, prep=prep, measure=measure)
        quiet = add_noise(co, p)
        dem = quiet.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        report(*dropped_probability(dem))  # matching must be able to use every error
        m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=correlated)
        true = add_noise(co, p, burst) if burst is not None else quiet
        if report_channel is not None:
            true = with_report_flips(true, co.ancilla_records, op, report_channel)
        det, obs = true.compile_detector_sampler(seed=seed + k).sample(shots, separate_observables=True)
        pred = m.decode_batch(det, enable_correlations=correlated) if correlated else m.decode_batch(det)
        wrong = pred != obs
        return ArmResult(shots, int(wrong.any(1).sum()), [int(x) for x in wrong.sum(0)])

    res = SweepResult(d, basis, p, shots, run(arms(d, 0)["A"], 0))
    for i, h in enumerate(holds):
        a = arms(d, h)
        res.held[h] = run(a["B"], 1 + 2 * i)
        res.wait[h] = run(a["C"], 2 + 2 * i)
    if report_channel is not None:
        from breakwater_qec.theory.planner import required_hold  # noqa: PLC0415
        from breakwater_qec.theory.tracks import RecoveryProfile, risk_at  # noqa: PLC0415

        prof = RecoveryProfile(report_channel, "report channel", tau=30.0)
        res.floor_wait = risk_at(prof, d + 1, d)
        for eps in (1e-3, 1e-6):
            res.required[eps] = required_hold(prof, d + 1, eps, n_max=400).exact
    return res
