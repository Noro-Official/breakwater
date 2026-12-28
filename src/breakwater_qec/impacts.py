"""Many impacts in one batch: every shot gets its own burst position, onset and strength.

`stim_burst.add_burst` puts one fixed burst into a circuit, so studying impacts that land anywhere on a chip at
any time meant building, analysing and compiling one circuit per impact. This module runs the circuit once in
Stim's `FlipSimulator` and draws each shot's burst errors with that shot's own impact, so a batch of 100,000
shots can hold 100,000 different impacts.

    import breakwater_qec as bw
    from breakwater_qec.impacts import ImpactDistribution, sample_impacts

    template = bw.preset_burst(circuit, "sycamore_2022")              # footprint, decay and strengths
    dist = ImpactDistribution(onset=(0, 20), scale=("lognormal", 0.0, 0.5))
    batch = sample_impacts(circuit, template, shots=50_000, distribution=dist, seed=1)
    batch.detectors, batch.observables, batch.impacts                  # one impact per shot

The errors are those of `add_burst` with the same rounds, strengths and channels (depolarising or twirled
amplitude damping, phase, readout flips), checked against it in the tests. Impacts are drawn uniformly over
the qubits' bounding box widened by `margin` decay lengths (an impact just off a patch still reaches it), at
onsets uniform over a range of rounds, with an optional strength multiplier per impact (a dose spread).

`rate_per_round` turns the batch into a Poisson process: each shot holds a burst only with probability
1 - exp(-rate * rounds), which is how a realistic impact rate enters a logical error budget. Shots without a
burst keep `impacts["hit"] == False`.

Readout flips on Pauli-product measurements are not drawn per shot here; a template with p_meas > 0 is refused
on such circuits (use `add_burst` for a fixed burst).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .stim_burst import (
    MEASUREMENTS,
    PRODUCT_MEASUREMENTS,
    Burst,
    check_circuit,
    check_qubits,
    layer_share,
    round_layers,
    round_plan,
)


@dataclass(frozen=True)
class ImpactDistribution:
    """Where, when and how hard impacts land.

    Parameters
    ----------
    positions : "uniform" or array_like, optional
        ``"uniform"`` over the qubits' bounding box widened by `margin` template lengths, or a (k, 2) array
        of points to draw from uniformly.
    margin : float, optional
        Widening of the bounding box, in template decay lengths (default 1).
    onset : float or tuple, optional
        A fixed round, or ``(lo, hi)`` for an onset uniform in [lo, hi) rounds.
    scale : float or tuple, optional
        Strength multiplier per impact: a number, ``("uniform", lo, hi)`` or ``("lognormal", mu, sigma)``.
        Its product with the template's p_depol, p_phase and p_meas is capped like any burst probability.
    rate_per_round : float, optional
        If given, a shot holds a burst only with probability 1 - exp(-rate_per_round * rounds).
    extra : dict, optional
        Free-form metadata, carried along unchanged.
    """

    positions: object = "uniform"
    margin: float = 1.0
    onset: float | tuple = 0.0
    scale: float | tuple = 1.0
    rate_per_round: float | None = None
    extra: dict = field(default_factory=dict)

    def draw(
        self, rng: np.random.Generator, n: int, lo: np.ndarray, hi: np.ndarray, length: float, rounds: int
    ):
        """Draw n impacts.

        Parameters
        ----------
        rng : numpy.random.Generator
        n : int
            Number of impacts.
        lo, hi : numpy.ndarray
            Corners of the qubits' bounding box.
        length : float
            The template's decay length, which sets the margin.
        rounds : int
            Rounds in the circuit, for the Poisson arrival probability.

        Returns
        -------
        tuple of numpy.ndarray
            ``(xy, onset, scale, hit)`` with shapes (n, 2), (n,), (n,) and (n,).
        """
        if isinstance(self.positions, str):
            if self.positions != "uniform":
                raise ValueError("positions must be 'uniform' or an array of points")
            a, b = lo - self.margin * length, hi + self.margin * length
            xy = rng.uniform(a, b, size=(n, 2))
        else:
            pts = np.asarray(self.positions, float).reshape(-1, 2)
            xy = pts[rng.integers(0, len(pts), n)]
        if isinstance(self.onset, (tuple, list)):
            on = rng.uniform(float(self.onset[0]), float(self.onset[1]), n)
        else:
            on = np.full(n, float(self.onset))
        if isinstance(self.scale, (tuple, list)):
            kind = self.scale[0]
            if kind == "uniform":
                sc = rng.uniform(float(self.scale[1]), float(self.scale[2]), n)
            elif kind == "lognormal":
                sc = rng.lognormal(float(self.scale[1]), float(self.scale[2]), n)
            else:
                raise ValueError(f"unknown scale distribution {kind!r}")
        else:
            sc = np.full(n, float(self.scale))
        if self.rate_per_round is None:
            hit = np.ones(n, bool)
        else:
            p = 1 - math.exp(-self.rate_per_round * rounds)
            hit = rng.random(n) < p
        return xy, on, sc, hit


@dataclass
class ImpactBatch:
    """Shots from `sample_impacts`, with the impact each shot received.

    Attributes
    ----------
    detectors : numpy.ndarray
        Detection events, shape (shots, num_detectors), bool.
    observables : numpy.ndarray
        Observable flips, shape (shots, num_observables), bool.
    impacts : dict
        ``x``, ``y``, ``onset``, ``scale`` and ``hit``, one entry per shot. ``hit`` is False for shots that
        drew no burst under a Poisson rate.
    """

    detectors: np.ndarray  # (shots, num_detectors) bool
    observables: np.ndarray  # (shots, num_observables) bool
    impacts: dict  # x, y, onset, scale, hit: one entry per shot

    def failures(self, predictions: np.ndarray) -> np.ndarray:
        """Per-shot logical failure for a decoder's predictions.

        Parameters
        ----------
        predictions : numpy.ndarray
            Predicted observable flips, shape (shots, num_observables).

        Returns
        -------
        numpy.ndarray
            Shape (shots,), True where any observable is predicted wrongly.
        """
        return (np.asarray(predictions, bool) != self.observables).any(axis=1)

    def save(
        self, path, *, circuit=None, burst: Burst | None = None, predictions: dict | None = None, **notes
    ):
        """Write the shots for someone else's decoder: one .npz file that needs only NumPy to read.

        It holds ``detectors`` (in Stim order), ``observables``, ``shot`` and the labels ``x``, ``y``, ``onset``,
        ``scale`` and ``hit``, one row per shot. Keep the labels away from a decoder that is meant to find the burst.

        Parameters
        ----------
        path : str or path
            Where to write; ``.npz`` is added if missing.
        circuit : stim.Circuit, optional
            The burst-free circuit, stored as text under ``circuit``.
        burst : stim_burst.Burst, optional
            The template, stored as JSON under ``burst``: footprint, decay time in rounds and peak strengths.
        predictions : dict, optional
            Decoder name to predicted flips, each stored as ``predictions_<name>``.
        **notes
            Anything else worth recording, such as ``cycle_time_us=1.1``; stored as JSON under ``notes``.

        Returns
        -------
        pathlib.Path
        """
        import json
        from dataclasses import asdict
        from pathlib import Path

        out: dict[str, Any] = {
            "detectors": self.detectors,
            "observables": self.observables,
            "shot": np.arange(len(self.detectors)),
        }
        out |= self.impacts
        for name, flips in (predictions or {}).items():
            flips = np.asarray(flips, bool)
            if flips.shape != self.observables.shape:
                raise ValueError(
                    f"predictions[{name!r}] has shape {flips.shape}, expected {self.observables.shape}"
                )
            out[f"predictions_{name}"] = flips
        if circuit is not None:
            out["circuit"] = np.array(str(circuit))
        if burst is not None:
            out["burst"] = np.array(json.dumps(asdict(burst), default=sorted).replace("Infinity", "1e999"))
        if notes:
            out["notes"] = np.array(json.dumps(notes))
        path = Path(path)
        path = path if path.suffix == ".npz" else path.with_name(path.name + ".npz")
        np.savez_compressed(path, **out)
        return path


def _strength(template: Burst, qxy: np.ndarray, x, y, onset, r: float, kind: str) -> np.ndarray:
    """(qubits, shots) burst strength at round r for per-shot impacts."""
    dt = r - onset  # (shots,)
    live = (dt >= 0) & (dt < template.duration)
    t = np.where(live, dt, 0.0)
    if template.length_final is None:
        L = np.full_like(t, template.length)
    else:
        L = template.length_final - (template.length_final - template.length) * np.exp(
            -t / template.spread_tau
        )
    tau = template.tau_phase if (kind == "phase" and template.tau_phase is not None) else template.tau
    d = np.hypot(qxy[:, 0:1] - x[None, :], qxy[:, 1:2] - y[None, :])
    return np.where(live[None, :], np.exp(-d / L[None, :]) * np.exp(-t / tau)[None, :], 0.0)


def sample_impacts(
    circuit,
    template: Burst,
    shots: int,
    distribution: ImpactDistribution | None = None,
    *,
    seed: int | None = None,
    batch_size: int = 4096,
    ticks_per_round: int | None = None,
) -> ImpactBatch:
    """Sample shots of a circuit, each with its own impact.

    The template supplies everything but position, onset and strength: footprint, decay, channels and
    protection. The errors match `stim_burst.add_burst` with the same burst in distribution, not bit for bit.

    Parameters
    ----------
    circuit : stim.Circuit
        A circuit with QUBIT_COORDS and detector time coordinates (or pass `ticks_per_round`).
    template : stim_burst.Burst
        The burst every impact is a copy of, moved and rescaled.
    shots : int
        Number of shots.
    distribution : ImpactDistribution, optional
        Where, when and how hard impacts land (default: uniform position, onset at round 0, the template's
        strength).
    seed : int, optional
        Seed for impacts and errors; the same seed gives the same batch.
    batch_size : int, optional
        Shots per `stim.FlipSimulator` pass (default 4096).
    ticks_per_round : int, optional
        TICKs per round, for circuits whose detectors carry no time coordinate.

    Returns
    -------
    ImpactBatch

    Raises
    ------
    ValueError
        If the template has p_meas > 0 and the circuit has Pauli-product measurements, or if rounds cannot be
        counted and the onset is not 0.
    """
    import stim

    dist = distribution or ImpactDistribution()
    xy = check_circuit(circuit, [template])
    if template.p_meas > 0 and any(i.name in PRODUCT_MEASUREMENTS for i in circuit.flattened()):
        raise ValueError(
            "per-shot readout flips on Pauli-product measurements are not supported; set p_meas=0"
        )
    mode, flat, starts, current = round_plan(circuit, ticks_per_round)
    inner, layers = round_layers(flat, starts) if template.through_round else ({}, {})
    rounds = max(starts.values(), default=0) + 1
    if mode == "none" and (not isinstance(dist.onset, (int, float)) or dist.onset > 0):
        raise ValueError(
            "the circuit gives no way to count rounds (no detector time coordinates): pass ticks_per_round"
        )
    qubits = np.array(sorted(xy), int)
    qxy = np.array([xy[q] for q in qubits], float).reshape(-1, 2)
    nq = int(max(circuit.num_qubits, qubits.max() + 1 if len(qubits) else 0))
    prot = np.array([q in template.protected for q in qubits])
    f = np.where(prot, template.protection_factor, 1.0)[:, None]
    rng = np.random.default_rng(seed)
    lo, hi = qxy.min(0), qxy.max(0)
    det_out: list[np.ndarray] = []
    obs_out: list[np.ndarray] = []
    imp: dict[str, list[np.ndarray]] = {"x": [], "y": [], "onset": [], "scale": [], "hit": []}
    done = 0
    idx = {int(q): i for i, q in enumerate(qubits)}
    checks = check_qubits(circuit)
    while done < shots:
        n = min(batch_size, shots - done)
        pos, on, sc, hit = dist.draw(rng, n, lo, hi, template.length, rounds)
        on_eff = np.where(hit, on, np.inf)  # shots without a burst never reach their onset
        sim = stim.FlipSimulator(batch_size=n, num_qubits=nq, seed=int(rng.integers(2**63)))
        shot = _Shots(sim, rng, template, qubits, qxy, f, pos, on_eff, sc, nq, n, idx, checks)
        for i, inst in enumerate(flat):
            if i in starts:
                shot.round_noise(starts[i], layer_share(template, layers.get(starts[i], 1), True))
            if i in inner:
                shot.round_noise(inner[i], layer_share(template, layers[inner[i]], False))
            shot.meas_noise(inst, current[i])
            sim.do(inst)
        det_out.append(sim.get_detector_flips().T.copy())
        obs_out.append(sim.get_observable_flips().T.copy())
        imp["x"].append(pos[:, 0])
        imp["y"].append(pos[:, 1])
        imp["onset"].append(on)
        imp["scale"].append(sc)
        imp["hit"].append(hit)
        done += n
    return ImpactBatch(
        np.concatenate(det_out),
        np.concatenate(obs_out),
        {k: np.concatenate(v) for k, v in imp.items()},
    )


@dataclass
class _Shots:
    """One batch of shots in the flip simulator, with each shot's impact."""

    sim: object
    rng: np.random.Generator
    template: Burst
    qubits: np.ndarray
    qxy: np.ndarray
    f: np.ndarray
    pos: np.ndarray
    onset: np.ndarray
    scale: np.ndarray
    nq: int
    n: int
    index: dict
    checks: frozenset = frozenset()

    def _apply(self, pauli: str, qs: np.ndarray, hit: np.ndarray) -> None:
        if not hit.any():
            return
        mask = np.zeros((self.nq, self.n), bool)
        mask[qs] = hit
        self.sim.broadcast_pauli_errors(pauli=pauli, mask=mask)  # type: ignore[attr-defined]

    def _strength(self, rows, r: float, kind: str) -> np.ndarray:
        return _strength(self.template, self.qxy[rows], self.pos[:, 0], self.pos[:, 1], self.onset, r, kind)

    def round_noise(self, r: float, share: float = 1.0) -> None:
        t, allq = self.template, slice(None)
        s = self._strength(allq, r, "depol")
        sz = self._strength(allq, r, "phase") if t.tau_phase is not None else s
        g = t.p_depol * s * self.f * self.scale[None, :] if t.p_depol > 0 else None
        pz_phase = np.minimum(0.5, t.p_phase * sz * self.scale[None, :]) if t.p_phase > 0 else None
        # add_burst leaves out any channel whose probability is at most `cutoff`; do the same per shot
        if t.relax_model == "depolarizing":
            if g is not None:
                g = np.where(np.minimum(g, 0.75) > t.cutoff, g, 0.0)
            if pz_phase is not None:
                pz_phase = np.where(pz_phase > t.cutoff, pz_phase, 0.0)
        elif g is not None or pz_phase is not None:
            # twirled: add_burst writes relaxation and phase as one Pauli channel and cuts on its total
            gg = np.clip(g, 0, 1) if g is not None else 0.0
            px = gg / 4
            pzr = (1 - np.sqrt(1 - gg)) / 2 - gg / 4
            ph = 1 - 2 * (pz_phase if pz_phase is not None else 0.0)
            lxy = (1 - 2 * (px + pzr)) * ph
            total = (3 - 2 * lxy - (1 - 4 * px)) / 4
            keep = total > t.cutoff
            if g is not None:
                g = np.where(keep, g, 0.0)
            if pz_phase is not None:
                pz_phase = np.where(keep, pz_phase, 0.0)
        if share < 1:
            top = 0.75 if t.relax_model == "depolarizing" else 1.0
            if g is not None:
                g = top * (1 - (1 - np.clip(g, 0, top) / top) ** share)
            if pz_phase is not None:
                pz_phase = 0.5 * (1 - (1 - 2 * pz_phase) ** share)
        if g is not None:
            u = self.rng.random(g.shape)
            if t.relax_model == "depolarizing":
                pd = np.minimum(g, 0.75)
                edges = [(k * pd / 3, (k + 1) * pd / 3) for k in range(3)]
            else:
                gg = np.clip(g, 0, 1)
                px = gg / 4
                pz = (1 - np.sqrt(1 - gg)) / 2 - gg / 4
                edges = [(0 * px, px), (px, 2 * px), (2 * px, 2 * px + pz)]
            for (a, b), pa in zip(edges, "XYZ", strict=True):
                self._apply(pa, self.qubits, (u >= a) & (u < b))
        if pz_phase is not None:
            self._apply("Z", self.qubits, self.rng.random(pz_phase.shape) < pz_phase)

    def meas_noise(self, inst, r: float) -> None:
        pa = MEASUREMENTS.get(inst.name)
        if pa is None or self.template.p_meas <= 0:
            return
        rows = np.array(
            [self.index[t.value] for t in inst.targets_copy() if t.is_qubit_target and t.value in self.index],
            int,
        )
        if self.template.checks_only:
            rows = rows[np.isin(self.qubits[rows], list(self.checks))]
        if not len(rows):
            return
        s = self._strength(rows, r, "meas")
        p = np.minimum(0.5, self.template.p_meas * s * self.f[rows] * self.scale[None, :])
        p = np.where(p > self.template.cutoff, p, 0.0)  # as add_burst: flips at most `cutoff` are left out
        self._apply(pa, self.qubits[rows], self.rng.random(p.shape) < p)
