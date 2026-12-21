"""Decoder-independent error floors after a split (PACER V14 Sec. IV.C; Recovery Theory Thm 3).

Two parts.

1. Is a set of measurements a track? `complement_check(circuit, tracks, observable)` checks on the circuit's
   own detector and observable definitions that flipping every measurement of a track leaves every
   detector unchanged and flips the target observable (Recovery Theory Sec. 9, failure mode 1). A track
   that fails exposes an absolute reference and gives no floor. `measurements_by_qubit` lists measurement
   indices per qubit, to build tracks from a seam's ancillas.

2. The floor. For each latent record U (a sampled shot before its final report flips), the per-track flip
   probabilities q_jt(U) give an oracle risk R(U) by Theorem 1 and V14 Eq. (5), computed conditionally and
   never from averaged readout rates. `conditional_floor` averages R(U) over samples and returns V14's
   confidence construction: cap each R(U) (capping can only lower the bound) and subtract a one-sided
   Hoeffding term, giving a lower confidence limit for inf_D R(D). `separation` combines it with a
   Clopper-Pearson upper limit for a held decoder's failures.

With hidden seam faults the floor still holds (they never shorten the required hold); with errors shared
between tracks the product formula fails and the floor must be computed jointly (see `theory.strip`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import beta

from .tracks import count_vulnerable, parity_risk, track_error


def _instruction_measurements(inst) -> int:
    import stim

    c = stim.Circuit()
    c.append(inst)
    return c.num_measurements


def measurement_maps(circuit):
    """Which measurements each detector and observable reads.

    Parameters
    ----------
    circuit : stim.Circuit

    Returns
    -------
    tuple of (list of set, dict)
        Detector supports in detector order, and ``{observable: support}``, each a set of absolute
        measurement indices.
    """
    import stim

    dets: list[set] = []
    obs: dict[int, set] = {}
    k = 0
    for inst in circuit.flattened():
        if isinstance(inst, stim.CircuitRepeatBlock):  # pragma: no cover (flattened has none)
            continue
        if inst.name == "DETECTOR":
            dets.append(_parity_support(k, inst))
        elif inst.name == "OBSERVABLE_INCLUDE":
            o = int(inst.gate_args_copy()[0])
            # a measurement included twice cancels: supports combine by symmetric difference
            obs[o] = obs.get(o, set()) ^ _parity_support(k, inst)
        else:
            k += _instruction_measurements(inst)
    return dets, obs


def _parity_support(k: int, inst) -> set:
    """Absolute measurement indices whose parity `inst` takes (a repeated record target cancels)."""
    out: set = set()
    for t in inst.targets_copy():
        if t.is_measurement_record_target:
            out ^= {k + t.value}
    return out


def measurements_by_qubit(circuit) -> dict[int, list[int]]:
    """Absolute measurement indices of each qubit's single-qubit measurements, in order.

    Parameters
    ----------
    circuit : stim.Circuit

    Returns
    -------
    dict
        ``{qubit: [measurement index, ...]}``; Pauli-product measurements are not included.
    """
    out: dict[int, list[int]] = {}
    k = 0
    for inst in circuit.flattened():
        n = _instruction_measurements(inst) if inst.name not in ("DETECTOR", "OBSERVABLE_INCLUDE") else 0
        if n and inst.name in ("M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"):
            for t in inst.targets_copy():
                out.setdefault(t.value, []).append(k)
                k += 1
        else:
            k += n
    return out


def complement_check(circuit, tracks: Sequence[Sequence[int]], observable: int = 0) -> list[dict]:
    """Check on a circuit's own detectors that sets of measurements are tracks.

    A track's full complement must flip no detector and must flip the target observable (Recovery Theory
    Sec. 9, failure mode 1). A set that fails gives the decoder an absolute reference, and the floor does not
    apply.

    Parameters
    ----------
    circuit : stim.Circuit
    tracks : sequence of sequence of int
        Each candidate track as absolute measurement indices.
    observable : int, optional
        Index of the target observable (default 0).

    Returns
    -------
    list of dict
        Per track: ``detectors_flipped``, ``flips_observable`` and ``is_track``.
    """
    dets, obs = measurement_maps(circuit)
    target = obs.get(observable, set())
    out = []
    for tr in tracks:
        T = set(tr)
        flipped = [i for i, d in enumerate(dets) if len(d & T) % 2]
        out.append(
            {
                "detectors_flipped": flipped,
                "flips_observable": len(target & T) % 2 == 1,
                "is_track": not flipped and len(target & T) % 2 == 1,
            }
        )
    return out


def oracle_risk(q_tracks: Sequence[Sequence[float]]) -> float:
    """Optimal parity risk for one latent record (Theorem 1 with V14 Eq. 5).

    Parameters
    ----------
    q_tracks : sequence of sequence of float
        Per-track conditional flip probabilities (possibly above 1/2 where readout depends on the state).

    Returns
    -------
    float
    """
    return parity_risk([track_error(np.asarray(q, float)).value for q in q_tracks])


def conditional_floor(
    samples: Sequence[Sequence[Sequence[float]]],
    cap: float = 0.01,
    alpha: float = 0.025,
    h: float | None = None,
) -> dict:
    """Lower confidence limit for every detector-only decoder's risk, from independent latent samples.

    samples: one entry per sample U, each a list of per-track flip-probability arrays q_jt(U).
    Returns the mean oracle risk, the capped mean, and the one-sided (1 - alpha) Hoeffding lower limit
    (V14 used cap 0.01 and log(40), i.e. alpha = 1/40). With h, also the mean count of vulnerable tracks
    (I + sqrt(V) <= h), the k of Recovery Theory Eq. (4).

    Parameters
    ----------
    samples : sequence
        One entry per sample U, each a list of per-track flip-probability arrays q_jt(U).
    cap : float, optional
        Cap on each sample's oracle risk (default 0.01, V14's value). Capping can only lower the bound.
    alpha : float, optional
        One-sided level (default 0.025, V14's 1/40).
    h : float, optional
        Vulnerability threshold; if given, also report the mean vulnerable-track count.

    Returns
    -------
    dict
        ``n``, ``mean``, ``capped_mean``, ``lower_limit`` and, with `h`, ``mean_vulnerable_tracks``.
    """
    r = np.array([oracle_risk(s) for s in samples])
    N = len(r)
    capped = np.minimum(r, cap)
    lcb = capped.mean() - cap * math.sqrt(math.log(1 / alpha) / (2 * N))
    out = {
        "n": N,
        "mean": float(r.mean()),
        "capped_mean": float(capped.mean()),
        "lower_limit": float(max(lcb, 0.0)),
    }
    if h is not None:
        out["mean_vulnerable_tracks"] = float(np.mean([count_vulnerable(s, h) for s in samples]))
    return out


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.025) -> float:
    """One-sided Clopper-Pearson upper limit at level 1 - alpha for k failures in n shots."""
    return 1.0 if k >= n else float(beta.ppf(1 - alpha, k + 1, n - k))


def separation(floor_lower: float, held_failures: int, held_shots: int, alpha: float = 0.025) -> dict:
    """V14's joint statement: the split floor against the held decoder's failures.

    Parameters
    ----------
    floor_lower : float
        Lower confidence limit of the split floor, from `conditional_floor`.
    held_failures, held_shots : int
        The held decoder's failures and shots.
    alpha : float, optional
        One-sided level of each limit (default 0.025), so the joint coverage is at least 1 - 2 alpha.

    Returns
    -------
    dict
        ``split_lower``, ``held_upper``, ``ratio_lower``, ``separated`` and ``joint_coverage``.
    """
    up = clopper_pearson_upper(held_failures, held_shots, alpha)
    return {
        "split_lower": floor_lower,
        "held_upper": up,
        "ratio_lower": floor_lower / up if up > 0 else math.inf,
        "separated": floor_lower > up,
        "joint_coverage": 1 - 2 * alpha,
    }
