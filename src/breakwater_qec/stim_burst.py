"""Impact bursts for any Stim circuit.

Takes a circuit that carries QUBIT_COORDS (every circuit Stim generates does, and most hand-built ones) and
returns a copy with a burst added: a spatially decaying, time-decaying error source centred on an impact
point. Rounds are counted from the circuit's SHIFT_COORDS time steps (the last coordinate, the convention
of Stim's generated circuits), or every `ticks_per_round` TICKs.

Strength of the burst on qubit q in round r, for t = r - onset with 0 <= t < duration:

    s(q, r) = exp(-dist(q, impact) / L(t)) * exp(-t / tau)

L(t) is `length`, or for a burst that spreads from a hot spot (as on Sycamore) it grows from `length` to
`length_final` over `spread_tau` rounds. The phase component may decay on its own time `tau_phase`: on
gap-engineered qubits relaxation dips last about 10 us while frequency shifts last about 1 ms.

At the start of every round in the window, each qubit takes

* a depolarising error with probability p_depol * s * f(q), the energy-relaxation and quasiparticle-
  tunnelling component (f = protection_factor on protected qubits, 1 otherwise);
* a Z error with probability p_phase * s, the correlated phase errors caused by impact-induced frequency
  shifts. Protection does not reduce it: on strongly gap-engineered qubits phase errors persist
  (Kurilovich et al., arXiv:2506.18228) while relaxation errors do not (McEwen et al., PRL 133, 240601);

and every measurement in the window is flipped with probability p_meas * s * f(q). Probabilities are capped
at 1/2. Bursts may start before the circuit's first round (negative onset), so a burst that spans many shots
in time is modelled shot by shot with `Burst.shifted`.

Typical use, one burst against a quiet decoder (D0) and the realised-burst decoder (F, an oracle):

    noisy = add_burst(circuit, Burst(x=3, y=3, onset=10, length=2.0, tau=20, p_depol=0.05))
    d0_dem = circuit.detector_error_model(decompose_errors=True)
    f_dem = noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)

or, for many bursts at scale, `sinter_tasks` builds sinter tasks for both decoders.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

MEASUREMENTS = {"M": "X", "MZ": "X", "MR": "X", "MRZ": "X", "MX": "Z", "MRX": "Z", "MY": "X", "MRY": "X"}
# Measurements of Pauli products: a burst's readout flip on them is not modelled. Circuits containing them are
# refused when a burst has p_meas > 0 (their qubits still receive the per-round relaxation and phase errors).
UNSUPPORTED_MEASUREMENTS = {"MPP", "MXX", "MYY", "MZZ"}


def xor_compose(p1: float, p2: float) -> float:
    """Probability that exactly one of two independent flips happens (two flips cancel: Z^2 = I)."""
    return p1 + p2 - 2 * p1 * p2


def depol_compose(p1: float, p2: float) -> float:
    """Two independent single-qubit depolarising channels as one: contractions (1 - 4p/3) multiply."""
    return 0.75 * (1 - (1 - 4 * p1 / 3) * (1 - 4 * p2 / 3))


@dataclass(frozen=True)
class Burst:
    x: float  # impact point, in the circuit's coordinate units
    y: float
    onset: float = 0.0  # round of impact (may be negative: the burst began before this shot)
    length: float = 2.0  # spatial decay length, coordinate units
    tau: float = 20.0  # decay time, rounds
    duration: float = math.inf  # rounds after onset beyond which the burst is cut off
    p_depol: float = 0.0  # depolarising probability per round at full strength (at most 3/4)
    p_phase: float = 0.0  # Z probability per round at full strength (not reduced by protection)
    p_meas: float = 0.0  # measurement flip probability at full strength
    protected: frozenset = field(default_factory=frozenset)  # qubit indices with hardened gaps
    protection_factor: float = 0.1
    cutoff: float = 1e-6  # skip probabilities below this
    tau_phase: float | None = None  # decay time of the phase component, rounds (None: same as tau)
    length_final: float | None = None  # footprint length the burst spreads to (None: no spreading)
    spread_tau: float = 1.0  # rounds over which the footprint grows from `length` to `length_final`

    def __post_init__(self):
        def finite(name):
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v)):
                raise ValueError(f"Burst.{name} must be a finite number, got {v!r}")

        for n in ("x", "y", "onset"):
            finite(n)
        for n in ("length", "tau", "spread_tau"):
            finite(n)
            if getattr(self, n) <= 0:
                raise ValueError(f"Burst.{n} must be positive, got {getattr(self, n)!r}")
        for n in ("tau_phase", "length_final"):
            v = getattr(self, n)
            if v is not None and not (math.isfinite(v) and v > 0):
                raise ValueError(f"Burst.{n} must be positive or None, got {v!r}")
        if not (self.duration > 0):
            raise ValueError(f"Burst.duration must be positive, got {self.duration!r}")
        for n, hi in (("p_depol", 0.75), ("p_phase", 0.5), ("p_meas", 0.5), ("protection_factor", 1.0)):
            v = getattr(self, n)
            if not (isinstance(v, (int, float)) and 0 <= v <= hi):
                raise ValueError(f"Burst.{n} must lie in [0, {hi}], got {v!r}")
        if not (0 <= self.cutoff < 0.5):
            raise ValueError(f"Burst.cutoff must lie in [0, 0.5), got {self.cutoff!r}")

    def length_at(self, dt: float) -> float:
        """Footprint decay length dt rounds after onset: grows from `length` toward `length_final`."""
        if self.length_final is None:
            return self.length
        return self.length_final - (self.length_final - self.length) * math.exp(-dt / self.spread_tau)

    def strength(self, xy: tuple[float, float], rnd: float, kind: str = "depol") -> float:
        """exp(-r / L(t)) exp(-t / tau) at distance r, t rounds after onset; the phase component decays with
        tau_phase when given."""
        dt = rnd - self.onset
        if dt < 0 or dt >= self.duration:
            return 0.0
        tau = self.tau_phase if (kind == "phase" and self.tau_phase is not None) else self.tau
        return math.exp(-math.hypot(xy[0] - self.x, xy[1] - self.y) / self.length_at(dt)) * math.exp(
            -dt / tau
        )

    def shifted(self, rounds: float) -> Burst:
        """The same burst seen from a shot that starts `rounds` later (for bursts spanning many shots)."""
        return replace(self, onset=self.onset - rounds)


def _coords(circuit) -> dict[int, tuple[float, float]]:
    return {
        q: (float(c[0]), float(c[1]) if len(c) > 1 else 0.0)
        for q, c in circuit.get_final_qubit_coordinates().items()
    }


def _unrolled(circuit):
    """Instructions in execution order with REPEAT blocks expanded (unlike flattened(), SHIFT_COORDS kept)."""
    import stim

    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            for _ in range(inst.repeat_count):
                yield from _unrolled(inst.body_copy())
        else:
            yield inst


def used_qubits(circuit) -> set[int]:
    """Qubits that any non-annotation instruction acts on."""
    out: set[int] = set()
    for inst in _unrolled(circuit):
        if inst.name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "TICK"):
            continue
        for t in inst.targets_copy():
            if t.is_qubit_target or t.is_x_target or t.is_y_target or t.is_z_target:
                out.add(t.value)
    return out


def check_circuit(
    circuit, bursts: Iterable[Burst] = (), allow_missing_coords: bool = False
) -> dict[int, tuple]:
    """Qubit positions, after checking the circuit can carry bursts: every used qubit has coordinates (unless
    allow_missing_coords, which leaves those qubits burst-free), and no Pauli-product measurement is present
    when a burst flips readouts."""
    xy = _coords(circuit)
    if not xy:
        raise ValueError("the circuit has no QUBIT_COORDS; bursts need qubit positions")
    missing = sorted(used_qubits(circuit) - set(xy))
    if missing and not allow_missing_coords:
        raise ValueError(
            f"qubits without QUBIT_COORDS would get no burst errors: {missing[:10]}"
            f"{' ...' if len(missing) > 10 else ''}; add coordinates or pass allow_missing_coords=True"
        )
    if any(b.p_meas > 0 for b in bursts):
        bad = sorted({i.name for i in _unrolled(circuit) if i.name in UNSUPPORTED_MEASUREMENTS})
        if bad:
            raise ValueError(
                f"readout flips (p_meas) are not modelled for {', '.join(bad)}; set p_meas = 0 or "
                "rewrite these measurements with single-qubit measurements"
            )
    return xy


RESETS = {"R", "RZ", "RX", "RY"}
PASSIVE = {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "MPAD"}


def round_plan(circuit, ticks_per_round: int | None = None) -> tuple[str, list, dict[int, int], list[int]]:
    """Where each round's burst noise goes, shared by add_burst and burst_reweight.probe_circuit.

    Returns (mode, instructions, starts, current): the unrolled instructions; starts[i] = r means round r's
    noise goes just before instruction i; current[i] is the round instruction i belongs to (for readout
    noise). Rounds are numbered as burst_fit.DetectorGrid numbers them (round r holds the operations whose
    errors first show in detectors at time t0 + r, t0 the earliest detector time):

    - mode "detectors": a round ends once its detectors are declared (times are each DETECTOR's last
      coordinate plus the SHIFT_COORDS time so far, so REPEAT-based and flat circuits number alike);
    - mode "ticks": every `ticks_per_round` TICKs (when given, or when no detector has a time);
    - mode "none": no way to count; everything is round 0.

    A round's noise goes before its first operation that is not a reset: noise before a reset would be
    erased by it, which is how round 0 was lost before the qubits' initial resets."""
    flat = list(_unrolled(circuit))
    det_times = [c[-1] for c in circuit.get_detector_coordinates().values() if len(c) >= 2]
    mode = "ticks" if ticks_per_round else ("detectors" if det_times else "none")
    t0 = min(det_times) if det_times else 0.0
    starts: dict[int, int] = {}
    current: list[int] = []
    emitted, pending, shift_t, ticks = -1, 0, 0.0, 0
    for i, inst in enumerate(flat):
        name = inst.name
        if name == "SHIFT_COORDS":
            a = inst.gate_args_copy()
            if a:
                shift_t += a[-1]
        elif name == "DETECTOR" and mode == "detectors":
            a = inst.gate_args_copy()
            if len(a) >= 2:
                pending = max(pending, int(round(shift_t + a[-1] - t0)) + 1)
        elif name == "TICK" and mode == "ticks":
            ticks += 1
            if ticks % ticks_per_round == 0:  # type: ignore[operator]
                pending += 1
        if name not in PASSIVE and name not in RESETS and pending > emitted:
            starts[i] = pending
            emitted = pending
        current.append(max(emitted, 0))
    return mode, flat, starts, current


def add_burst(
    circuit,
    bursts: Burst | Iterable[Burst],
    ticks_per_round: int | None = None,
    allow_missing_coords: bool = False,
):
    """A copy of `circuit` with the bursts' errors added. Needs QUBIT_COORDS on every qubit the circuit uses
    (see `check_circuit`). Overlapping bursts compose exactly: Z and readout flips by XOR, depolarising
    channels through their contraction factors.

    Rounds come from `round_plan`: from the detectors' time coordinates (REPEAT, SHIFT_COORDS and flat
    circuits alike), or from TICKs when `ticks_per_round` is given, numbered as `burst_fit.DetectorGrid`
    numbers them, so a burst with onset r first shows in round r's detectors. A circuit with no way to count
    rounds refuses a burst after round 0 instead of silently dropping it."""
    import stim

    bursts = [bursts] if isinstance(bursts, Burst) else list(bursts)
    xy = check_circuit(circuit, bursts, allow_missing_coords)
    mode, flat, starts, current = round_plan(circuit, ticks_per_round)
    if mode == "none" and any(b.onset > 0 for b in bursts):
        raise ValueError(
            "the circuit gives no way to count rounds (no detector time coordinates): pass ticks_per_round"
        )
    qubits = sorted(xy)
    out = stim.Circuit()

    def round_noise(r: float):
        dep: dict[float, list[int]] = {}
        ph: dict[float, list[int]] = {}
        for q in qubits:
            pd = pz = 0.0
            for b in bursts:
                s = b.strength(xy[q], r)
                sz = b.strength(xy[q], r, "phase") if b.tau_phase is not None else s
                if s <= 0 and sz <= 0:
                    continue
                f = b.protection_factor if q in b.protected else 1.0
                pd = depol_compose(pd, min(0.75, b.p_depol * s * f))
                pz = xor_compose(pz, min(0.5, b.p_phase * sz))
            if pd > bursts[0].cutoff:
                dep.setdefault(round(min(pd, 0.75), 9), []).append(q)
            if pz > bursts[0].cutoff:
                ph.setdefault(round(min(pz, 0.5), 9), []).append(q)
        for p, qs in dep.items():
            out.append("DEPOLARIZE1", qs, p)
        for p, qs in ph.items():
            out.append("Z_ERROR", qs, p)

    def meas_noise(inst, r: float):
        flip = MEASUREMENTS.get(inst.name)
        if flip is None:
            return
        groups: dict[float, list[int]] = {}
        for t in inst.targets_copy():
            if not t.is_qubit_target:
                continue
            q = t.value
            p = 0.0
            for b in bursts:
                s = b.strength(xy.get(q, (math.inf, math.inf)), r)
                if s > 0:
                    f = b.protection_factor if q in b.protected else 1.0
                    p = xor_compose(p, min(0.5, b.p_meas * s * f))
            if p > bursts[0].cutoff:
                groups.setdefault(round(p, 9), []).append(q)
        for p, qs in groups.items():
            out.append(f"{flip}_ERROR", qs, p)

    for i, inst in enumerate(flat):
        if i in starts:
            round_noise(starts[i])
        meas_noise(inst, current[i])
        out.append(inst)
    return out


def sinter_tasks(
    circuit,
    bursts: Iterable[Burst],
    metadata: dict | None = None,
    decoders=("D0", "F"),
    burst_aware_name: str = "breakwater-burst-aware",
):
    """sinter tasks for each burst: D0 decodes with the burst-free model, F with the realised burst's model,
    and E (if asked for) with Breakwater's burst-aware decoder, which estimates the burst from the syndrome.

    D0 and E are passed the quiet circuit's error model explicitly, so sinter decodes the noisy samples with
    it. D0 and F tasks leave the decoder to `sinter.collect(decoders=[...])` (usually "pymatching"); E tasks
    name `burst_aware_name`, which `sinter_decoders.decoders(template, [circuit])` provides as a custom
    decoder. Every task's metadata records the decoder and the burst.
    """
    import sinter

    quiet = circuit.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
    tasks = []
    for i, b in enumerate(bursts):
        noisy = add_burst(circuit, b)
        meta = {**(metadata or {}), "burst": i, "x": b.x, "y": b.y, "onset": b.onset}
        if "D0" in decoders:
            tasks.append(
                sinter.Task(
                    circuit=noisy, detector_error_model=quiet, json_metadata={**meta, "decoder": "D0"}
                )
            )
        if "E" in decoders:
            tasks.append(
                sinter.Task(
                    circuit=noisy,
                    detector_error_model=quiet,
                    decoder=burst_aware_name,
                    json_metadata={**meta, "decoder": "E"},
                )
            )
        if "F" in decoders:
            f = noisy.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
            tasks.append(
                sinter.Task(circuit=noisy, detector_error_model=f, json_metadata={**meta, "decoder": "F"})
            )
    return tasks


def failure_rates(circuit, burst: Burst, shots: int, seed: int = 0) -> dict[str, float]:
    """Logical failure rate of one burst under D0 and F, without sinter (pymatching only)."""
    import pymatching

    noisy = add_burst(circuit, burst)
    det, obs = noisy.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    out = {}
    for name, c in (("D0", circuit), ("F", noisy)):
        m = pymatching.Matching.from_detector_error_model(
            c.detector_error_model(decompose_errors=True, ignore_decomposition_failures=True)
        )
        out[name] = float((m.decode_batch(det) != obs).any(1).mean())
    q_det, q_obs = circuit.compile_detector_sampler(seed=seed + 1).sample(shots, separate_observables=True)
    m0 = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    out["quiet"] = float((m0.decode_batch(q_det) != q_obs).any(1).mean())
    return out
