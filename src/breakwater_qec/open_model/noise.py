"""Open noise models for compiled operations: a circuit-level background and a correlated burst.

Background (`add_noise`, SI1000-like at strength p): two-qubit depolarizing p after every CX layer,
single-qubit depolarizing p/10 after every single-qubit gate layer, reset and measurement flips of 2p and
5p, and idle depolarizing p/10 on every qubit not acted on in a layer.

Burst (`Burst`): an impact at (x, y) mm starting in round `onset`. Each qubit at distance r receives a dose
exp(-r / length) and the burst decays over rounds as exp(-(t - onset) / tau_rounds), cut after
`duration_rounds`. In every affected round, with s = dose * decay:
data qubits are depolarized with probability p_data * s * data_factor (data keep the strong gap, as in
PACER, so data_factor is small); ancillas are depolarized at reset with probability p_ancilla * s, and
their measurement reports flip with probability p_report * s. Protected ancillas (`protected`) see their
burst probabilities multiplied by `protection_factor`. Separately, every qubit takes a Z error with
probability p_phase * dose * decay whether protected or not: the correlated phase errors that persist on
gap-engineered qubits (Kurilovich et al. 2025), decaying with `tau_phase` if it is given. Probabilities are capped at 0.5.

The parameters are explicit and documented so that they can be set from measurements
(`breakwater_qec.physics_ranges`) rather than taken from any one simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Burst:
    x_mm: float
    y_mm: float
    onset: int
    length_mm: float = 2.0
    tau_rounds: float = 5.0
    duration_rounds: int = 25
    p_data: float = 0.2
    p_ancilla: float = 0.2
    p_report: float = 0.2
    data_factor: float = 0.1
    p_phase: float = 0.0  # Z errors from impact-induced frequency shifts; NOT reduced by protection
    tau_phase: float | None = None  # decay of p_phase in rounds; None: tau_rounds. Measured shifts last ~1 ms
    pitch_mm: float = 1.15  # physical size of one unit of the operation's lattice step (2 coords)
    protected: frozenset = field(default_factory=frozenset)  # operation site ids
    protection_factor: float = 0.1
    data_sites: frozenset = field(default_factory=frozenset)  # data qubits take data_factor instead

    def raw(self, xy: tuple[float, float], rnd: int) -> float:
        """dose * decay, before protection."""
        if rnd < self.onset or rnd >= self.onset + self.duration_rounds:
            return 0.0
        x, y = xy[0] * self.pitch_mm / 2.0, xy[1] * self.pitch_mm / 2.0
        return math.exp(-math.hypot(x - self.x_mm, y - self.y_mm) / self.length_mm) * math.exp(
            -(rnd - self.onset) / self.tau_rounds
        )

    def phase(self, xy: tuple[float, float], rnd: int) -> float:
        """dose * decay for the Z errors, which may outlast the relaxation."""
        if self.tau_phase is None:
            return self.raw(xy, rnd)
        if rnd < self.onset:
            return 0.0
        dose = self.raw(xy, self.onset)
        return dose * math.exp(-(rnd - self.onset) / self.tau_phase)

    def strength(self, xy: tuple[float, float], site: int, rnd: int) -> float:
        if rnd < self.onset or rnd >= self.onset + self.duration_rounds:
            return 0.0
        x, y = xy[0] * self.pitch_mm / 2.0, xy[1] * self.pitch_mm / 2.0
        r = math.hypot(x - self.x_mm, y - self.y_mm)
        s = math.exp(-r / self.length_mm) * math.exp(-(rnd - self.onset) / self.tau_rounds)
        return s * (self.protection_factor if site in self.protected and site not in self.data_sites else 1.0)


def add_noise(compiled, p: float, burst: Burst | None = None, site_of_qubit: dict | None = None):
    """A noisy copy of `compiled.circuit` (stim.Circuit) with background p and an optional burst.

    Rounds are counted by the ancilla measurement instructions the compiler emits (one per round).
    """
    import stim  # noqa: PLC0415

    site_of_qubit = site_of_qubit or {q: s for s, q in compiled.qubit_index.items()}
    lines: list[str] = []  # text parses about ten times faster than Stim's append from Python
    nq = compiled.circuit.num_qubits
    rnd = 0
    touched: set[int] = set()

    def emit(name: str, qs, arg: float | None = None) -> None:
        lines.append(f"{name}{'' if arg is None else f'({float(arg)!r})'} {' '.join(map(str, qs))}")

    def idle():
        idle_q = [q for q in range(nq) if q not in touched]
        if idle_q and p > 0:
            emit("DEPOLARIZE1", idle_q, p / 10)

    def burst_layer():
        if burst is None:
            return
        groups: dict[float, list[int]] = {}
        for q in range(nq):
            s = burst.strength(compiled.coords[q], site_of_qubit[q], rnd)
            pr = min(
                0.5, burst.p_ancilla * s if q in ancilla_qubits else burst.p_data * s * burst.data_factor
            )
            if pr > 1e-9:
                groups.setdefault(round(pr, 9), []).append(q)
        for pr, qs in groups.items():
            emit("DEPOLARIZE1", qs, pr)
        if burst.p_phase > 0:
            zg: dict[float, list[int]] = {}
            for q in range(nq):
                pz = min(0.5, burst.p_phase * burst.phase(compiled.coords[q], rnd))
                if pz > 1e-9:
                    zg.setdefault(round(pz, 9), []).append(q)
            for pz, qs in zg.items():
                emit("Z_ERROR", qs, pz)

    ancilla_qubits = {compiled.qubit_index[a["site"]] for a in compiled.ancilla_records}
    for inst in compiled.circuit.flattened():
        name = inst.name
        if name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"):
            lines.append(str(inst))
            continue
        if name == "TICK":
            idle()
            touched = set()
            lines.append(str(inst))
            continue
        targets = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        if name in ("R", "RX"):
            lines.append(str(inst))
            if p > 0:
                emit("X_ERROR" if name == "R" else "Z_ERROR", targets, 2 * p)
            if targets and all(q in ancilla_qubits for q in targets):
                burst_layer()  # once per round, when the round's ancillas are reset
        elif name in ("M", "MX"):
            is_anc = targets and all(q in ancilla_qubits for q in targets)
            if is_anc and burst is not None:
                # per-qubit report flips: split the instruction by flip probability
                # in target order, so the record order is unchanged
                for q in targets:
                    s = burst.strength(compiled.coords[q], site_of_qubit[q], rnd)
                    pr = min(0.5, 5 * p + burst.p_report * s) if p > 0 else min(0.5, burst.p_report * s)
                    emit(name, [q], round(pr, 9))
            else:
                emit(name, targets, 5 * p) if p > 0 else lines.append(str(inst))
            if is_anc:
                rnd += 1
        elif name in ("CX", "CNOT"):
            lines.append(str(inst))
            if p > 0:
                emit("DEPOLARIZE2", targets, p)
        elif name in ("H",):
            lines.append(str(inst))
            if p > 0 and targets:
                emit("DEPOLARIZE1", targets, p / 10)
        else:
            lines.append(str(inst))
        touched |= set(targets)
    return stim.Circuit("\n".join(lines))
