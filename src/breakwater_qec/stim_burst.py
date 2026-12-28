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

Errors land at the start of every round in the window, or a share `through_round` of them is spread evenly over the
round's TICKs. In each round, each qubit takes

* a depolarising error with probability p_depol * s * f(q), the energy-relaxation and quasiparticle-
  tunnelling component (f = protection_factor on protected qubits, 1 otherwise);
* a Z error with probability p_phase * s, the correlated phase errors caused by impact-induced frequency
  shifts. Protection does not reduce it: on strongly gap-engineered qubits phase errors persist
  (Kurilovich et al., arXiv:2506.18228) while relaxation errors do not (McEwen et al., PRL 133, 240601);

and every measurement in the window is flipped with probability p_meas * s * f(q), or with `checks_only` every
measurement of a check qubit but not the final readout of the data. Probabilities are capped at 1/2. Bursts may start before the circuit's first round (negative onset), so a burst that spans many shots
in time is modelled shot by shot with `Burst.shifted`.

`relax_model="twirled_amplitude_damping"` replaces the depolarising component by the Pauli twirl of amplitude
damping with gamma = p_depol * s * f: X and Y with gamma/4 each, Z with (1 - sqrt(1 - gamma))/2 - gamma/4.
Relaxation is biased towards X and Y errors, which symmetric depolarising noise does not capture. Several
bursts on one qubit compose exactly through the channels' Pauli eigenvalues.

Pauli-product measurements (MPP, MXX, MYY, MZZ) receive readout flips too: each product's result is flipped
with the XOR-combination of its qubits' flip probabilities (the instruction is split into one instruction
per product so that each carries its own probability; the measurement record is unchanged). The fast
reweighting model (`burst_reweight`) does not yet model those flips and refuses them.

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

from .matchability import dropped_probability, matcher_for, report

MEASUREMENTS = {"M": "X", "MZ": "X", "MR": "X", "MRZ": "X", "MX": "Z", "MRX": "Z", "MY": "X", "MRY": "X"}
# Measurements of Pauli products. add_burst flips their results; the reweighting model (burst_reweight) does
# not, and refuses them when a burst has p_meas > 0.
UNSUPPORTED_MEASUREMENTS = {"MPP", "MXX", "MYY", "MZZ"}
PRODUCT_MEASUREMENTS = UNSUPPORTED_MEASUREMENTS
RELAX_MODELS = ("depolarizing", "twirled_amplitude_damping")


def xor_compose(p1: float, p2: float) -> float:
    """Probability that exactly one of two independent flips happens (two flips cancel: Z^2 = I)."""
    return p1 + p2 - 2 * p1 * p2


def depol_compose(p1: float, p2: float) -> float:
    """Two independent single-qubit depolarising channels as one: contractions (1 - 4p/3) multiply."""
    return 0.75 * (1 - (1 - 4 * p1 / 3) * (1 - 4 * p2 / 3))


# Nobody knows when in a round a burst's errors land. Assuming half of them arrive through the round loses almost
# nothing if they all land at its start, and keeps a gain if they are spread evenly (docs/DECODERS.md).
SEARCH_THROUGH_ROUND = 0.5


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
    checks_only: bool = False  # p_meas flips check measurements only, not the final readout of data qubits
    relax_model: str = "depolarizing"  # or "twirled_amplitude_damping" (see the module docstring)
    # Share of each round's p_depol and p_phase that arrives evenly through the round's layers (its TICKs). The rest
    # lands at the start of the round. 0: all at the start. 1: spread evenly. None, not known: a simulated burst
    # then puts all of it at the start, and a decoder that searches for bursts assumes SEARCH_THROUGH_ROUND.
    through_round: float | None = None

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
        s = self.through_round
        if s is not None and not (isinstance(s, (int, float)) and 0 <= s <= 1):
            raise ValueError(f"Burst.through_round must lie in [0, 1] or be None, got {s!r}")
        if self.relax_model not in RELAX_MODELS:
            raise ValueError(f"Burst.relax_model must be one of {RELAX_MODELS}, got {self.relax_model!r}")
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


def split_channel(p: float, share: float, full: float) -> float:
    """The probability which, applied 1 / `share` times, makes a channel of probability `p`.

    `full` is the channel's saturation value: 3/4 for depolarising, 1/2 for a flip, 1 for amplitude damping."""
    return p if share == 1.0 else full * (1 - max(0.0, 1 - p / full) ** share)


def relax_pauli(gamma: float, model: str) -> tuple[float, float, float]:
    """Pauli probabilities of a burst's relaxation component.

    Parameters
    ----------
    gamma : float
        Strength of the component, ``p_depol * s * f`` (template probability times footprint strength times
        protection factor).
    model : str
        ``"depolarizing"`` (``gamma`` capped at 3/4, split evenly over X, Y, Z) or
        ``"twirled_amplitude_damping"`` (the Pauli twirl of amplitude damping with damping ``gamma``,
        capped at 1).

    Returns
    -------
    tuple of float
        ``(px, py, pz)``.
    """
    if model == "depolarizing":
        g = min(gamma, 0.75)
        return g / 3, g / 3, g / 3
    g = min(max(gamma, 0.0), 1.0)
    return g / 4, g / 4, (1 - math.sqrt(1 - g)) / 2 - g / 4


def pauli_eigenvalues(px: float, py: float, pz: float) -> tuple[float, float, float]:
    """Pauli-transfer eigenvalues of a single-qubit Pauli channel.

    Independent Pauli channels on one qubit compose by multiplying these eigenvalues.

    Parameters
    ----------
    px, py, pz : float
        Probabilities of an X, Y and Z error.

    Returns
    -------
    tuple of float
        ``(lx, ly, lz)``, the factors by which the channel shrinks X, Y and Z.
    """
    return 1 - 2 * (py + pz), 1 - 2 * (px + pz), 1 - 2 * (px + py)


def pauli_from_eigenvalues(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
    """Inverse of `pauli_eigenvalues`.

    Parameters
    ----------
    lx, ly, lz : float
        Pauli-transfer eigenvalues of a single-qubit Pauli channel.

    Returns
    -------
    tuple of float
        ``(px, py, pz)``, the channel's X, Y and Z error probabilities.
    """
    return (1 + lx - ly - lz) / 4, (1 - lx + ly - lz) / 4, (1 - lx - ly + lz) / 4


def independent_paulis(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
    """Independent X, Y, Z channels with the same Pauli-transfer eigenvalues.

    This is the form a Stim detector error model uses: three independent flips that together reproduce the
    channel exactly.

    Parameters
    ----------
    lx, ly, lz : float
        Pauli-transfer eigenvalues; all must be positive.

    Returns
    -------
    tuple of float
        ``(qx, qy, qz)``, independent flip probabilities whose composition has eigenvalues
        ``(lx, ly, lz)``.
    """
    a = math.sqrt(max(ly * lz / lx, 0.0))  # 1 - 2 qx
    b = math.sqrt(max(lx * lz / ly, 0.0))
    c = math.sqrt(max(lx * ly / lz, 0.0))
    return (1 - a) / 2, (1 - b) / 2, (1 - c) / 2


def _coords(circuit) -> dict[int, tuple[float, float]]:
    xy = {
        q: (float(c[0]), float(c[1]) if len(c) > 1 else 0.0)
        for q, c in circuit.get_final_qubit_coordinates().items()
    }
    return xy or _chain(circuit)


def _chain(circuit) -> dict[int, tuple[float, float]]:
    """Positions on a line, qubit q at (q, 0), for a circuit that is plainly a chain in index order, as Stim's
    generated repetition code is; otherwise none. Plainly means: two-qubit gates join neighbouring indices only,
    and the detectors' coordinates (x, round) name exactly the check qubits."""
    where = [c for c in circuit.get_detector_coordinates().values()]
    if not where or any(len(c) != 2 for c in where):
        return {}
    pairs = {
        "CX",
        "CNOT",
        "ZCX",
        "CZ",
        "ZCZ",
        "CY",
        "ZCY",
        "XCZ",
        "XCX",
        "ISWAP",
        "SWAP",
        "SQRT_ZZ",
        "SQRT_ZZ_DAG",
    }
    for inst in _unrolled(circuit):
        if inst.name in PRODUCT_MEASUREMENTS:
            return {}
        if inst.name in pairs:
            q = [t.value for t in inst.targets_copy()]
            if any(abs(a - b) != 1 for a, b in zip(q[::2], q[1::2])):
                return {}
    if {c[0] for c in where} != {float(q) for q in check_qubits(circuit)}:
        return {}
    return {q: (float(q), 0.0) for q in sorted(used_qubits(circuit))}


def check_qubits(circuit) -> frozenset[int]:
    """The qubits that are measured again and again, or measured and reset in one step: the checks, as opposed to
    the data qubits, which are read out once at the end."""
    seen: dict[int, int] = {}
    for inst in _unrolled(circuit):
        if inst.name in MEASUREMENTS:
            for t in inst.targets_copy():
                if t.is_qubit_target:
                    seen[t.value] = seen.get(t.value, 0) + (2 if inst.name.startswith("MR") else 1)
    return frozenset(q for q, n in seen.items() if n > 1)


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
    circuit,
    bursts: Iterable[Burst] = (),
    allow_missing_coords: bool = False,
    product_readout: bool = False,
) -> dict[int, tuple]:
    """Qubit positions, after checking the circuit can carry bursts: every used qubit has coordinates (unless
    allow_missing_coords, which leaves those qubits burst-free), and no Pauli-product measurement is present
    when a burst flips readouts (unless product_readout, which the caller sets when it models those flips
    itself, as `add_burst` does)."""
    xy = _coords(circuit)
    if not xy:
        raise ValueError(
            "the circuit has no QUBIT_COORDS; bursts need qubit positions (for a chain of qubits in index order, "
            "bw.with_line_coords(circuit) adds them)"
        )
    missing = sorted(used_qubits(circuit) - set(xy))
    if missing and not allow_missing_coords:
        raise ValueError(
            f"qubits without QUBIT_COORDS would get no burst errors: {missing[:10]}"
            f"{' ...' if len(missing) > 10 else ''}; add coordinates or pass allow_missing_coords=True"
        )
    if any(b.p_meas > 0 for b in bursts) and not product_readout:
        bad = sorted({i.name for i in _unrolled(circuit) if i.name in UNSUPPORTED_MEASUREMENTS})
        if bad:
            raise ValueError(
                f"readout flips (p_meas) are not modelled here for {', '.join(bad)}; set p_meas = 0, "
                "use add_burst (which flips product measurements), or rewrite them as single-qubit "
                "measurements"
            )
    return xy


RESETS = {"R", "RZ", "RX", "RY"}
PASSIVE = {"TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS", "QUBIT_COORDS", "MPAD"}


def detector_time(coords) -> float:
    """The time in a detector's coordinates: the third if there are three or more, else the last.

    Stim's circuits write (x, y, t) or (x, t). Some tools append more, such as Chromobius's colour in (x, y, t, colour),
    which must not be read as time."""
    return float(coords[2] if len(coords) >= 3 else coords[-1])


def _is_noise(inst) -> bool:
    """Whether the instruction only adds errors: no gate, reset or measurement."""
    import stim

    kind = stim.gate_data(inst.name)
    return kind.is_noisy_gate and not kind.produces_measurements and not kind.is_reset


def _acts_before_reset(flat, i: int) -> bool:
    """Whether instruction i is noise that a reset follows before any gate: burst noise put there would be erased."""
    for inst in flat[i:]:
        if inst.name in RESETS:
            return True
        if inst.name not in PASSIVE and not _is_noise(inst):
            return False
    return False


def _round_ends(circuit, flat, t0: float) -> dict[int, int]:
    """{instruction: round}: the instruction that makes the last measurement any detector of that round uses.

    Taken from the measurements, not from where the DETECTOR lines sit, so declaring detectors late changes nothing."""
    made_by: list[int] = []  # the instruction behind each measurement so far
    last: dict[int, int] = {}
    shift = 0.0
    for i, inst in enumerate(flat):
        made_by += [i] * inst.num_measurements
        if inst.name == "SHIFT_COORDS":
            a = inst.gate_args_copy()
            shift += detector_time(a) if a else 0.0
        elif inst.name == "DETECTOR":
            a, uses = inst.gate_args_copy(), [t.value for t in inst.targets_copy()]
            if len(a) >= 2 and uses:
                r = int(round(shift + detector_time(a) - t0))
                last[r] = max(last.get(r, -1), max(made_by[len(made_by) + k] for k in uses))
    ends: dict[int, int] = {}
    for r, i in last.items():
        ends[i] = max(ends.get(i, r), r)
    return ends


def round_plan(circuit, ticks_per_round: int | None = None) -> tuple[str, list, dict[int, int], list[int]]:
    """Where each round's burst noise goes, shared by add_burst and burst_reweight.probe_circuit.

    Returns (mode, instructions, starts, current): the unrolled instructions; starts[i] = r means round r's
    noise goes just before instruction i; current[i] is the round instruction i belongs to (for readout
    noise). Rounds are numbered as burst_fit.DetectorGrid numbers them (round r holds the operations whose
    errors first show in detectors at time t0 + r, t0 the earliest detector time):

    - mode "detectors": a round ends once the measurements its detectors use are made (times are each DETECTOR's
      `detector_time` plus the SHIFT_COORDS time so far, so REPEAT-based and flat circuits number alike);
    - mode "ticks": every `ticks_per_round` TICKs (when given, or when no detector has a time);
    - mode "none": no way to count; everything is round 0.

    A round's noise goes before its first operation that is not a reset, nor noise that a reset follows: noise
    before a reset would be erased by it, which is how round 0 was lost before the qubits' initial resets."""
    flat = list(_unrolled(circuit))
    det_times = [detector_time(c) for c in circuit.get_detector_coordinates().values() if len(c) >= 2]
    mode = "ticks" if ticks_per_round else ("detectors" if det_times else "none")
    t0 = min(det_times) if det_times else 0.0
    starts: dict[int, int] = {}
    current: list[int] = []
    ends = _round_ends(circuit, flat, t0) if mode == "detectors" else {}
    emitted, pending, ticks = -1, 0, 0
    due = 0  # the round to start once the noise written right after a measurement is past
    for i, inst in enumerate(flat):
        name = inst.name
        if due > pending and (name in PASSIVE or not _is_noise(inst)):
            pending = due
        if name == "TICK" and mode == "ticks":
            ticks += 1
            if ticks % ticks_per_round == 0:  # type: ignore[operator]
                pending += 1
        if (
            name not in PASSIVE
            and name not in RESETS
            and pending > emitted
            and not _acts_before_reset(flat, i)
        ):
            starts[i] = pending
            emitted = pending
        current.append(max(emitted, 0))
        if i in ends:
            due = max(due, ends[i] + 1)
    return mode, flat, starts, current


def round_layers(flat: list, starts: dict[int, int]) -> tuple[dict[int, int], dict[int, int]]:
    """The TICKs inside each round, where errors that arrive during the round go.

    `flat` and `starts` are what `round_plan` returns. Returns (inner, layers): inner[i] = r means instruction i is
    a TICK inside round r; layers[r] is the round's number of layers, its start included. The TICKs that follow a
    round's last operation belong to no round: the next round's start covers them."""
    inner: dict[int, int] = {}
    layers: dict[int, int] = {}
    now, waiting = None, []  # type: ignore[var-annotated]
    for i, inst in enumerate(flat):
        if i in starts:
            now, waiting = starts[i], []
            layers[now] = 1
        if now is None:
            continue
        if inst.name == "TICK":
            waiting.append(i)
        elif inst.name not in PASSIVE and inst.name not in RESETS and not _is_noise(inst):
            for j in waiting:
                inner[j] = now
            layers[now] += len(waiting)
            waiting = []
    return inner, layers


def layer_share(burst: Burst, layers: int, first: bool) -> float:
    """The share of a round's error that one of its `layers` gets."""
    s = burst.through_round or 0.0
    return s / layers + (1 - s if first else 0.0)


def for_search(burst: Burst) -> Burst:
    """A burst template for a decoder that searches: an unset `through_round` becomes SEARCH_THROUGH_ROUND."""
    return replace(burst, through_round=SEARCH_THROUGH_ROUND) if burst.through_round is None else burst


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
    xy = check_circuit(circuit, bursts, allow_missing_coords, product_readout=True)
    mode, flat, starts, current = round_plan(circuit, ticks_per_round)
    twirled = any(b.relax_model != "depolarizing" for b in bursts)
    top = {"depolarizing": 0.75, "twirled_amplitude_damping": 1.0}
    if mode == "none" and any(b.onset > 0 for b in bursts):
        raise ValueError(
            "the circuit gives no way to count rounds (no detector time coordinates): pass ticks_per_round"
        )
    qubits = sorted(xy)
    checks = check_qubits(circuit) if any(b.checks_only for b in bursts) else frozenset()
    out = stim.Circuit()
    inner, layers = round_layers(flat, starts) if any(b.through_round for b in bursts) else ({}, {})

    def round_noise_pauli(r: float, first: bool = True):
        groups: dict[tuple, list[int]] = {}
        for q in qubits:
            lx = ly = lz = 1.0
            for b in bursts:
                s = b.strength(xy[q], r)
                sz = b.strength(xy[q], r, "phase") if b.tau_phase is not None else s
                if s <= 0 and sz <= 0:
                    continue
                f = b.protection_factor if q in b.protected else 1.0
                w = layer_share(b, layers.get(int(r), 1), first)
                g = split_channel(min(top[b.relax_model], b.p_depol * s * f), w, top[b.relax_model])
                ex, ey, ez = pauli_eigenvalues(*relax_pauli(g, b.relax_model))
                pz = split_channel(min(0.5, b.p_phase * sz), w, 0.5)
                lx, ly, lz = lx * ex * (1 - 2 * pz), ly * ey * (1 - 2 * pz), lz * ez
            px, py, pz = pauli_from_eigenvalues(lx, ly, lz)
            if px + py + pz > bursts[0].cutoff:
                groups.setdefault((round(px, 12), round(py, 12), round(pz, 12)), []).append(q)
        for (px, py, pz), qs in groups.items():
            out.append("PAULI_CHANNEL_1", qs, [max(px, 0.0), max(py, 0.0), max(pz, 0.0)])

    def round_noise(r: float, first: bool = True):
        if twirled:
            return round_noise_pauli(r, first)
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
                w = layer_share(b, layers.get(int(r), 1), first)
                pd = depol_compose(pd, split_channel(min(0.75, b.p_depol * s * f), w, 0.75))
                pz = xor_compose(pz, split_channel(min(0.5, b.p_phase * sz), w, 0.5))
            if pd > bursts[0].cutoff:
                dep.setdefault(round(min(pd, 0.75), 9), []).append(q)
            if pz > bursts[0].cutoff:
                ph.setdefault(round(min(pz, 0.5), 9), []).append(q)
        for p, qs in dep.items():
            out.append("DEPOLARIZE1", qs, p)
        for p, qs in ph.items():
            out.append("Z_ERROR", qs, p)

    def product_flip(qs: list[int], r: float) -> float:
        p = 0.0
        for q in qs:
            for b in bursts:
                s = b.strength(xy.get(q, (math.inf, math.inf)), r)
                if s > 0:
                    f = b.protection_factor if q in b.protected else 1.0
                    p = xor_compose(p, min(0.5, b.p_meas * s * f))
        return p

    def product_measurement(inst, r: float) -> bool:  # noqa: C901
        """Append a Pauli-product measurement with its readout flips; False if it carries none."""
        if inst.name not in PRODUCT_MEASUREMENTS or not any(b.p_meas > 0 for b in bursts):
            return False
        base = inst.gate_args_copy()
        base_p = base[0] if base else 0.0
        targets = inst.targets_copy()
        products: list[list] = []
        if inst.name == "MPP":
            products = mpp_products(targets)
        else:
            products = [targets[i : i + 2] for i in range(0, len(targets), 2)]
        for prod in products:
            p = xor_compose(base_p, product_flip([t.value for t in prod], r))
            if inst.name == "MPP":
                tt: list = []
                for k, t in enumerate(prod):
                    if k:
                        tt.append(stim.target_combiner())
                    tt.append(t)
            else:
                tt = list(prod)
            out.append(inst.name, tt, [p] if p > 0 else [])
        return True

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
                if b.checks_only and q not in checks:
                    continue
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
        if i in inner:
            round_noise(inner[i], first=False)
        if product_measurement(inst, current[i]):
            continue
        meas_noise(inst, current[i])
        out.append(inst)
    return out


def mpp_products(targets) -> list[list]:
    """Split an MPP instruction's targets into its Pauli products.

    Scans left to right; targets joined by a combiner (``*``) belong to one product. A qubit may appear in
    several products.

    Parameters
    ----------
    targets : list of stim.GateTarget
        The instruction's targets, as ``stim.CircuitInstruction.targets_copy()`` returns them.

    Returns
    -------
    list of list of stim.GateTarget
        One list per product, combiners removed, in measurement order.
    """
    products: list[list] = []
    joined = False
    for t in targets:
        if t.is_combiner:
            joined = True
            continue
        if joined and products:
            products[-1].append(t)
        else:
            products.append([t])
        joined = False
    return products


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
    # sinter picks the decoder later and it may accept hyperedges, so this only warns
    report(*dropped_probability(quiet), "warn")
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


def failure_rates(
    circuit, burst: Burst, shots: int, seed: int = 0, correlated: bool = True
) -> dict[str, float]:
    """Logical failure rate of one burst under D0 (burst-blind) and F (told the burst), and D0's rate with no
    burst ("quiet"). Both use PyMatching's correlated matching unless `correlated=False`."""

    noisy = add_burst(circuit, burst)
    det, obs = noisy.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    out = {}
    for name, c in (("D0", circuit), ("F", noisy)):
        m = matcher_for(c, correlated=correlated)
        out[name] = float((m.decode_batch(det) != obs).any(1).mean())
    q_det, q_obs = circuit.compile_detector_sampler(seed=seed + 1).sample(shots, separate_observables=True)
    m0 = matcher_for(circuit, correlated=correlated)
    out["quiet"] = float((m0.decode_batch(q_det) != q_obs).any(1).mean())
    return out
