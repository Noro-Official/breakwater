"""Pause, confirm, then hold or merge again: a controller for a lattice-surgery CNOT hit by a burst.

A lost ZZ parity can be measured again until the XX merge starts, and never after (PACER V48, Theorem 4). So the
controller need not commit to a long delay on the first hint of a burst. It works in two steps:

1. Just before the ZZ merge would end, a loose test on the detection events so far (or an outside alert) asks for
   a pause of a few rounds before XX.
2. At the end of the pause a strict test, with the extra rounds of evidence, either lets the gate go on or commits
   to the full delay: the merge is held, or the patches separate and merge again just before XX.

Both tests use only detection events already measured when the decision is made. `Watcher` computes them, `Plan`
names the circuits, `Controller` makes the two decisions and `study` scores policies on simulated bursts.

How a policy is scored: circuits that share their first rounds also share the law of those rounds, so a policy's
failure probability is the sum over its branches of P(this branch is chosen and the gate fails), each estimated on
the branch's own circuit with its own shots. No branch ever sees data from after its decision.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

PREP, MEASURE = {"A": "X"}, {"A": "Z"}


@dataclass(frozen=True)
class Plan:
    """Timing of the controller. All lengths are in syndrome rounds.

    delay: rounds XX is put off once a burst is confirmed. pause: rounds XX is put off while checking.
    merge_rounds: length of the second merge (None: d). latency: rounds between the last detection events a
    decision may use and the round it changes."""

    distance: int
    delay: int = 50
    pause: int = 4
    merge_rounds: int | None = None
    latency: int = 2

    def __post_init__(self) -> None:
        if self.pause < 1 or self.latency < 0:
            raise ValueError("pause must be >= 1 and latency >= 0")
        if self.delay < self.pause + self.again + 1:
            raise ValueError("delay must cover the pause, a separate round and the second merge")

    @property
    def again(self) -> int:
        return self.distance if self.merge_rounds is None else int(self.merge_rounds)

    @property
    def first_round(self) -> int:
        """Last round whose detection events the first decision may use."""
        return 2 * self.distance - self.latency

    @property
    def second_round(self) -> int:
        """Last round whose detection events the second decision may use."""
        return self.first_round + self.pause

    def circuits(self) -> dict[str, dict]:
        """Arguments of `operations.cnot` for every branch.

        "go": no delay. "pause": the merge stays open for the pause, then XX. "hold": the merge stays open for
        the whole delay. "again": open for the pause, then separate, then merged again. "apart": separate for the
        pause, then XX. "apart_again": separate from the first merge until the second."""
        m = self.again
        return {
            "go": {"gap": 0},
            "pause": {"gap": 0, "hold": self.pause},
            "hold": {"gap": 0, "hold": self.delay},
            "again": {"hold": self.pause, "gap": self.delay - self.pause - m, "merge_again": m},
            "apart": {"gap": self.pause},
            "apart_again": {"gap": self.delay - m, "merge_again": m},
        }


#: How each policy uses the circuits: (statistic, circuit after a pause that finds nothing, circuit once confirmed).
#: A policy without a pause has None in the middle.
POLICIES = {
    "count, hold": ("count", None, "hold"),
    "evidence, hold": ("evidence", None, "hold"),
    "count, pause, hold": ("count", "pause", "hold"),
    "evidence, pause, hold": ("evidence", "pause", "hold"),
    "evidence, pause, merge again": ("evidence", "pause", "again"),
    "evidence, separate, merge again": ("evidence", "apart", "apart_again"),
}


ALERT = "alert, "


# ------------------------------------------------------------------------------------------------ circuits


def compiled(d: int, basis: str, link_merges: bool = True, **kw):
    """The compiled CNOT of one branch, with its operation. link_merges: see `compile_operation`."""
    from breakwater_qec import operations as ops  # noqa: PLC0415
    from breakwater_qec.open_model.compile import compile_operation  # noqa: PLC0415

    op = ops.cnot(d, pre=d + 1, post=d, **kw)
    return op, compile_operation(op, basis, prep=PREP, measure=MEASURE, link_merges=link_merges)


@dataclass
class Prefix:
    """The detectors a decision may use, in an order that is the same for every circuit sharing the prefix."""

    index: np.ndarray  # detector numbers in this circuit
    coords: np.ndarray  # (x, y, round), sorted
    parity: np.ndarray  # True for checks of the type the ZZ merge measures

    @classmethod
    def of(cls, op, co, last_round: int) -> Prefix:
        c = co.circuit.get_detector_coordinates()
        xyz = np.array([c[i] for i in range(len(c))], float)
        idx = np.flatnonzero(xyz[:, 2] <= last_round)
        idx = idx[np.lexsort((xyz[idx, 0], xyz[idx, 1], xyz[idx, 2]))]
        role = {tuple(map(float, xy)): op.role[s] for s, xy in op.coordinates.items()}
        z = np.array([role[(x, y)] == "Z-anc" for x, y, _ in xyz[idx]])
        return cls(idx, xyz[idx], z)


def _responses(co, last_round: int, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which of the detectors `use` each possible burst error flips, for rounds up to last_round.

    Returns (hit, report), boolean arrays (rounds, qubits, detectors): flipped by an X or a Z error on a qubit when
    the round's ancillas have just been reset, and by a wrong report."""
    import stim  # noqa: PLC0415

    anc = {co.qubit_index[a["site"]] for a in co.ancilla_records}
    nq = co.circuit.num_qubits
    pieces, cur, at = [], stim.Circuit(), []  # at[i]: what may strike between pieces i and i + 1
    for inst in co.circuit.flattened():
        targets = [t.value for t in inst.targets_copy() if t.is_qubit_target]
        on_anc = bool(targets) and all(q in anc for q in targets)
        if on_anc and inst.name == "M":
            pieces.append(cur)
            cur = stim.Circuit()
            at.append("report")
        cur.append(inst)
        if on_anc and inst.name == "R":
            pieces.append(cur)
            cur = stim.Circuit()
            at.append("reset")
    pieces.append(cur)
    hit, report = (np.zeros((last_round + 1, nq, len(use)), bool) for _ in range(2))
    for r in range(last_round + 1):
        sim = stim.FlipSimulator(batch_size=3 * nq, disable_stabilizer_randomization=True)
        sim.do(stim.Circuit(f"I {nq - 1}"))
        n = {"reset": -1, "report": -1}
        for i, piece in enumerate(pieces):
            sim.do(piece)
            if i == len(at):
                break
            n[at[i]] += 1
            if n[at[i]] != r:
                continue
            for k, pauli, when in ((0, "X", "reset"), (1, "Z", "reset"), (2, "X", "report")):
                if at[i] == when:
                    mask = np.zeros((nq, 3 * nq), bool)
                    q = np.arange(nq) if k < 2 else np.array(sorted(anc))
                    mask[q, k * nq + q] = True
                    sim.broadcast_pauli_errors(pauli=pauli, mask=mask)
        flips = sim.get_detector_flips()[use].T
        hit[r] = flips[:nq] | flips[nq : 2 * nq]
        report[r] = flips[2 * nq :]
    return hit, report


# ------------------------------------------------------------------------------------------------ evidence


class Watcher:
    """Reads the detection events of a prefix and says how strongly they point to a burst worth waiting out.

    "count" is the largest number of detection events in two consecutive rounds, the trigger of the published
    studies. "evidence" is the largest log-likelihood ratio, burst against no burst, over a bank of bursts that
    differ in place, start and strength. It reads only the checks of the type the ZZ merge measures, so phase errors,
    which waiting does not cure, do not add to it. It is a sum of weights over the detection events, so a
    controller can keep it up to date with one addition per event and candidate."""

    def __init__(
        self, op, co, last_round: int, p: float, bank: list, seed: int = 7, quiet_shots: int = 20000
    ):
        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        self.prefix = Prefix.of(op, co, last_round)
        self.last_round = last_round
        use = self.prefix.index[self.prefix.parity]
        det = add_noise(co, p).compile_detector_sampler(seed=seed).sample(quiet_shots)[:, use]
        # smoothed: some boundary checks fire only a few times in the calibration sample
        p0 = np.clip((det.sum(0) + 0.5) / (quiet_shots + 1), 1e-5, 0.4)
        hit, report = (a.reshape(-1, len(use)).astype(np.float32) for a in _responses(co, last_round, use))
        anc = {co.qubit_index[a["site"]] for a in co.ancilla_records}
        nq = co.circuit.num_qubits
        is_anc = np.array([q in anc for q in range(nq)])
        xy = np.array([co.coords[q] for q in range(nq)], float)
        rounds = np.arange(last_round + 1)
        depol, flip = [], []
        for b in bank:
            dose = np.exp(-np.hypot(*(xy * b.pitch_mm / 2 - (b.x_mm, b.y_mm)).T) / b.length_mm)
            decay = np.where(rounds >= b.onset, np.exp(-(rounds - b.onset) / b.tau_rounds), 0.0)
            s = decay[:, None] * dose
            p_hit = np.minimum(0.5, s * np.where(is_anc, b.p_ancilla, b.p_data * b.data_factor))
            depol.append(np.log1p(-4 / 3 * p_hit).ravel())
            flip.append(np.log1p(-2 * np.minimum(0.49, s * b.p_report)).ravel())
        log = np.asarray(depol, np.float32) @ hit + np.asarray(flip, np.float32) @ report
        p1 = 0.5 * (1 - (1 - 2 * p0) * np.exp(log.astype(float)))
        self.weights = np.asarray(np.log(p1 / p0) - np.log((1 - p1) / (1 - p0)), np.float32)
        self.offsets = np.asarray(np.log((1 - p1) / (1 - p0)).sum(1), np.float32)

    def follow(self, op, co) -> Prefix:
        """The same prefix in another circuit; an error if the two circuits differ before the decision."""
        other = Prefix.of(op, co, self.last_round)
        if other.coords.shape != self.prefix.coords.shape or (other.coords != self.prefix.coords).any():
            raise ValueError("the circuits differ before the decision round")
        return other

    def count(self, det: np.ndarray, prefix: Prefix) -> np.ndarray:
        rounds = prefix.coords[:, 2].astype(int)
        per = np.zeros((len(det), self.last_round + 2), np.int32)
        x = det[:, prefix.index]
        for r in np.unique(rounds):
            per[:, r + 1] = x[:, rounds == r].sum(1)
        return (per[:, 1:] + per[:, :-1]).max(1).astype(np.float32)

    def weigh(self, events) -> np.ndarray:
        """The evidence from the prefix's own events (shots x detectors, in the order of `prefix.coords`)."""
        x = np.atleast_2d(np.asarray(events))
        if x.shape[1] != len(self.prefix.index):
            raise ValueError(f"expected {len(self.prefix.index)} detection events per shot, got {x.shape[1]}")
        x = x[:, self.prefix.parity].astype(np.float32)
        return (x @ self.weights.T + self.offsets).max(1)

    def evidence(self, det: np.ndarray, prefix: Prefix) -> np.ndarray:
        return self.weigh(det[:, prefix.index])

    def read(self, det: np.ndarray, prefix: Prefix) -> dict[str, np.ndarray]:
        return {"count": self.count(det, prefix), "evidence": self.evidence(det, prefix)}


# ------------------------------------------------------------------------------------------------ bursts


#: How a burst that relaxes a check qubit with probability g per round enters the open noise model. The channels of
#: 128 impacts of the released PACER simulator (d = 9, plateau amplitude) give the fall-off of 1.4 mm and data qubits
#: that relax 0.076 times as often. The other two numbers are one calibration: with 0.38 g of depolarizing and 0.08 g
#: of report flips, impacts of 5 keV or more fail the standard gate about as often as in PACER V48 (3.6%).
DEPOLARIZE, REPORT, DATA, LENGTH_MM = 0.38, 0.08, 0.076, 1.4


def _burst(x: float, y: float, onset: int, s: float, tau: float, length_mm: float, phase: float = 0.0):
    from breakwater_qec.open_model.noise import Burst  # noqa: PLC0415

    return Burst(x, y, onset, length_mm, tau, 10_000, DEPOLARIZE * s, DEPOLARIZE * s, REPORT * s, DATA, phase,
                 1000.0)  # fmt: skip


@dataclass(frozen=True)
class Population:
    """Simulated impacts: uniform in position over the gate, log-uniform in energy, random start round.

    size: relaxation errors of a median impact in its first round, summed over the check qubits at distance 9. It is
    2.07 in the released PACER simulator's plateau convention, and about a third of that in its weaker one.
    phase: peak Z error per round, which decays over 1,000 rounds. onset: first round of every burst; None draws it
    uniformly up to the last round of the standard ZZ merge, so some impacts come too late for any trigger."""

    size: float = 2.07
    tau: float = 30.0
    length_mm: float = LENGTH_MM
    phase: float = 0.013
    energy: tuple[float, float] = (0.5, 10.0)
    onset: int | None = None
    seed: int = 2026122410

    def scale(self) -> float:
        """Relaxation probability per keV at the point of impact that gives `size`, found at distance 9."""
        from breakwater_qec import operations as ops  # noqa: PLC0415

        op = ops.cnot(9, gap=0)
        checks = np.array([op.coordinates[q] for q in op.sites if op.role[q] != "data"], float) * 1.15 / 2
        rng = np.random.default_rng(12345)
        at = rng.uniform(checks.min(0), checks.max(0), (2000, 2))
        e = np.exp(rng.uniform(math.log(0.5), math.log(10.0), 2000))
        dose = np.exp(-np.hypot(*(checks[None] - at[:, None]).transpose(2, 0, 1)) / self.length_mm)
        a, b = 1e-4, 10.0
        for _ in range(40):
            mid = math.sqrt(a * b)
            low = np.median(np.minimum(1.0, mid * e[:, None] * dose).sum(1)) < self.size
            a, b = (mid, b) if low else (a, mid)
        return math.sqrt(a * b)

    def draw(self, op, n: int) -> list:
        rng = np.random.default_rng(self.seed + op.distance)
        xy = np.array([op.coordinates[q] for q in op.sites], float) * 1.15 / 2
        lo, hi, scale = xy.min(0), xy.max(0), self.scale()
        out = []
        for _ in range(n):
            x, y = lo + (hi - lo) * rng.random(2)
            s = scale * math.exp(rng.uniform(*np.log(self.energy)))
            start = int(rng.integers(0, 2 * op.distance + 1))
            onset = start if self.onset is None else self.onset
            out.append(_burst(float(x), float(y), onset, s, self.tau, self.length_mm, self.phase))
        return out


def bank(op, last_round: int, tau: float = 30.0, length_mm: float = LENGTH_MM) -> list:
    """The bursts "evidence" looks for: along both seams, every third start round, at two strengths.

    A burst on the ZZ seam spoils the reports of the merge under way. One on the XX seam spoils the merge that has
    not started yet, and putting it off helps there too."""
    d, u = op.distance, 1.15 / 2
    seam = 2 * d + 1
    along = np.linspace(1, 2 * d - 1, max(3, (d + 1) // 2))
    places = [(x, seam + off) for off in (-3, 0, 3) for x in along]
    places += [(seam + off, y) for off in (-3, 0, 3) for y in along]
    return [
        _burst(x * u, y * u, onset, s, tau, length_mm)
        for x, y in places
        for onset in range(0, last_round, 3)
        for s in (0.25, 0.8)
    ]


# ------------------------------------------------------------------------------------------------ the controller


class Controller:
    """The two decisions, for detection events as they come off a device or a simulator.

        c = Controller(Plan(9), basis="Z")
        c.first_detectors            # (x, y, round) of the events the first decision reads, in order
        c.first(events)              # "go" or "pause" for every shot
        c.second(later_events)       # "go" or "wait"; only for shots that paused

    rate: at most this fraction of burst-free gates is delayed in full. pause_rate: the same for the pause. alert:
    an outside sensor's flag, which asks for the pause only. While paused the merge stays open. After "wait", hold
    it open for the rest of `plan.delay`, or separate and merge again right before XX; both work about equally well.
    The thresholds are set on simulated burst-free shots at background strength p, or on your own burst-free events
    with `recalibrate`."""

    def __init__(
        self,
        plan: Plan,
        basis: str = "Z",
        *,
        p: float = 1e-3,
        rate: float = 1e-3,
        pause_rate: float = 0.05,
        quiet_shots: int = 200_000,
        seed: int = 2026122420,
    ):
        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        self.plan, self.rate, self.pause_rate = plan, rate, pause_rate
        self.op, self.compiled = compiled(plan.distance, basis, **plan.circuits()["pause"])
        self._first, self._second = (
            Watcher(self.op, self.compiled, r, p, bank(self.op, r))
            for r in (plan.first_round, plan.second_round)
        )
        sampler = add_noise(self.compiled, p).compile_detector_sampler(seed=seed)
        a, b = self._first.prefix.index, self._second.prefix.index
        one, two = [], []
        for left in range(quiet_shots, 0, -5000):
            det = sampler.sample(min(left, 5000))
            one.append(self._first.weigh(det[:, a]))
            two.append(self._second.weigh(det[:, b]))
        self._set(np.concatenate(one), np.concatenate(two))

    @property
    def first_detectors(self) -> np.ndarray:
        return self._first.prefix.coords

    @property
    def second_detectors(self) -> np.ndarray:
        return self._second.prefix.coords

    def _set(self, one: np.ndarray, two: np.ndarray) -> None:
        self.loose = threshold(one, self.pause_rate)
        self.confirm = threshold(np.where(one >= self.loose, two, -np.inf), self.rate)

    def recalibrate(self, first_events, second_events) -> None:
        """Set both thresholds from burst-free gates: the events each decision would read, one row per gate."""
        one, two = self._first.weigh(first_events), self._second.weigh(second_events)
        if len(one) != len(two):
            raise ValueError("give both decisions' events for the same gates")
        if len(one) * self.rate < 10:
            raise ValueError(f"a false-delay rate of {self.rate:g} needs at least {10 / self.rate:.0f} gates")
        self._set(one, two)

    def first(self, events, alert=False) -> np.ndarray:
        """ "go" or "pause" per shot, from the events up to `plan.first_round`."""
        return np.where((self._first.weigh(events) >= self.loose) | np.asarray(alert, bool), "pause", "go")

    def second(self, events) -> np.ndarray:
        """ "go" or "wait" per paused shot, from the events up to `plan.second_round`."""
        return np.where(self._second.weigh(events) >= self.confirm, "wait", "go")


# ------------------------------------------------------------------------------------------------ the study


def threshold(quiet: np.ndarray, rate: float) -> float:
    """Smallest value that at most a fraction `rate` of burst-free shots reach, strictly above the tail."""
    s = np.sort(quiet)[::-1]
    k = int(math.floor(rate * len(s)))
    return float(np.nextafter(s[k], np.float32(np.inf)))


@dataclass
class Setup:
    """Circuits, matchers, watchers and thresholds of one plan and preparation, built once."""

    plan: Plan
    basis: str
    p: float = 1e-3
    rates: tuple[float, ...] = (1e-2, 1e-3)
    pause_rate: float = 0.05
    quiet_shots: int = 200_000
    seed: int = 2026122420
    thresholds: dict = field(default_factory=dict)
    quiet: dict = field(default_factory=dict)  # measured rates on burst-free shots

    def __post_init__(self) -> None:
        import pymatching  # noqa: PLC0415

        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        d, pl = self.plan.distance, self.plan
        self.circuits = {k: compiled(d, self.basis, **kw) for k, kw in pl.circuits().items()}
        self.matchers = {
            k: pymatching.Matching.from_detector_error_model(
                add_noise(co, self.p).detector_error_model(decompose_errors=True), enable_correlations=True
            )
            for k, (_op, co) in self.circuits.items()
        }
        op = self.circuits["go"][0]
        self.first = Watcher(op, self.circuits["go"][1], pl.first_round, self.p, bank(op, pl.first_round))
        late = bank(op, pl.second_round)
        self.second = {
            k: Watcher(self.circuits[k][0], self.circuits[k][1], pl.second_round, self.p, late)
            for k in ("pause", "apart")
        }
        self.kind = {"go": None, "pause": "pause", "hold": "pause", "again": "pause", "apart": "apart",
                     "apart_again": "apart"}  # fmt: skip
        self.prefix1 = {k: self.first.follow(*c) for k, c in self.circuits.items()}
        self.prefix2 = {
            k: self.second[kind].follow(*self.circuits[k])
            for k, kind in self.kind.items()
            if kind is not None
        }
        self._calibrate()

    def read(self, name: str, det: np.ndarray) -> dict:
        """Both statistics at both decisions for shots of one circuit (the second only if it has the pause)."""
        out = {1: self.first.read(det, self.prefix1[name])}
        kind = self.kind[name]
        if kind is not None:
            out[2] = self.second[kind].read(det, self.prefix2[name])
        return out

    def _calibrate(self) -> None:
        from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

        for j, kind in enumerate(("pause", "apart")):
            sampler = add_noise(self.circuits[kind][1], self.p).compile_detector_sampler(
                seed=self.seed + 10 * j + (self.basis == "X")
            )
            parts: list[dict] = []
            left = self.quiet_shots
            while left > 0:
                n = min(left, 5000)
                parts.append(self.read(kind, sampler.sample(n)))
                left -= n
            for stat in ("count", "evidence"):
                one, two = (np.concatenate([x[t][stat] for x in parts]) for t in (1, 2))
                loose = threshold(one, self.pause_rate)
                for rate in self.rates:
                    joint = np.where(one >= loose, two, -np.inf)
                    confirm = threshold(joint, rate)
                    self.thresholds[(kind, stat, rate)] = (threshold(one, rate), loose, confirm)
                    self.quiet[f"{kind} {stat} @{rate:g}"] = {
                        "paused": float((one >= loose).mean()),
                        "delayed": float((joint >= confirm).mean()),
                        "delayed_after_false_alert": float((two >= confirm).mean()),
                    }

    def branch(self, policy: str, rate: float, name: str, stats: dict, alert: bool = False) -> np.ndarray:
        """Shots of circuit `name` that `policy` would have sent down this very circuit."""
        stat, middle, last = POLICIES[policy]
        strict, loose, confirm = self.thresholds[(middle or "pause", stat, rate)]
        one = stats[1][stat]
        if middle is None:
            fired = one >= strict
            return fired if name == last else ~fired if name == "go" else np.zeros(len(one), bool)
        paused = one >= loose
        if alert:
            paused[:] = True
        if name == "go":
            return ~paused
        if name not in (middle, last):
            return np.zeros(len(one), bool)
        sure = stats[2][stat] >= confirm
        return paused & (sure if name == last else ~sure)


def score(setup: Setup, burst, shots: int, seed: int) -> dict[str, float]:
    """Expected failures in `shots` gates hit by this burst, for no delay, each fixed delay and every policy.

    "alert, ..." is the same policy when an outside sensor flags every burst in time. The alert asks for the pause,
    never for the full delay."""
    from breakwater_qec.open_model.noise import add_noise  # noqa: PLC0415

    keys = [
        f"{a}{p} @{r:g}"
        for p, use in POLICIES.items()
        for a in ("", ALERT)
        for r in setup.rates
        if use[1] or not a
    ]
    out: dict[str, float] = dict.fromkeys(keys, 0)
    fixed = {"go": "never", "hold": "always hold", "again": "always merge again"}
    for k, (name, (_op, co)) in enumerate(setup.circuits.items()):
        det, obs = add_noise(co, setup.p, burst).compile_detector_sampler(seed=seed + k).sample(
            shots, separate_observables=True
        )  # fmt: skip
        stats = setup.read(name, det)
        take = {key: setup.branch(*_split(key), name, stats, key.startswith(ALERT)) for key in keys}
        need = np.ones(shots, bool) if name in fixed else np.logical_or.reduce(list(take.values()))
        wrong = np.zeros(shots, bool)
        if need.any():
            pred = setup.matchers[name].decode_batch(det[need], enable_correlations=True)
            wrong[need] = (pred != obs[need]).any(1)
        for key, t in take.items():
            out[key] += int((wrong & t).sum())
        if name in fixed:
            out[fixed[name]] = int(wrong.sum())
        for key, t in take.items():
            if name == POLICIES[_split(key)[0]][2]:
                out[f"delayed: {key}"] = int(t.sum())
    return out


def _split(key: str) -> tuple[str, float]:
    policy, rate = key.removeprefix(ALERT).split(" @")
    return policy, float(rate)


def study(
    plan: Plan,
    population: Population | None = None,
    *,
    impacts: int = 64,
    shots: int = 512,
    setups: dict[str, Setup] | None = None,
    seed: int = 2026122430,
    progress=None,
) -> dict:
    """Every policy on the same simulated impacts, both preparations. Returns a JSON-ready dictionary."""
    from breakwater_qec import operations as ops  # noqa: PLC0415

    population = population or Population()
    setups = setups or {b: Setup(plan, b) for b in ("Z", "X")}
    bursts = population.draw(
        ops.cnot(plan.distance, pre=plan.distance + 1, post=plan.distance, gap=0), impacts
    )
    rows = []
    for i, b in enumerate(bursts):
        row = {basis: score(s, b, shots, seed + 100 * i + 50 * (basis == "X")) for basis, s in setups.items()}
        rows.append(
            {"x_mm": b.x_mm, "y_mm": b.y_mm, "onset": b.onset, "strength": b.p_ancilla / DEPOLARIZE, **row}
        )
        if progress:
            progress(i + 1, len(bursts))
    s = next(iter(setups.values()))
    return {
        "plan": asdict(plan),
        "population": asdict(population),
        "p": s.p,
        "shots": shots,
        "seed": seed,
        "pause_rate": s.pause_rate,
        "quiet_shots": s.quiet_shots,
        "quiet": {b: x.quiet for b, x in setups.items()},
        "impacts": rows,
    }


def summarise(result: dict, reps: int = 20000, seed: int = 0) -> dict[str, dict]:
    """Failures, ratio to no delay and share of the fixed hold's benefit kept, with 95% intervals over impacts."""
    rows = result["impacts"]
    bases = [b for b in ("Z", "X") if b in rows[0]]
    keys = [k for k in rows[0][bases[0]] if not k.startswith("delayed")]
    v = {k: np.array([sum(r[b][k] for b in bases) for r in rows], float) for k in keys}
    draws = np.random.default_rng(seed).integers(0, len(rows), size=(reps, len(rows)))
    never, hold = v["never"], v["always hold"]
    out = {}
    for k in keys:
        n, a, h = (x[draws].sum(1) for x in (never, v[k], hold))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio, kept = a / n, np.where(n > h, (n - a) / (n - h), np.nan)
        gain = never.sum() - hold.sum()
        out[k] = {
            "failures": int(v[k].sum()),
            "ratio": float(v[k].sum() / never.sum()),
            "ratio_95": [float(q) for q in np.nanpercentile(ratio, [2.5, 97.5])],
            "kept": float((never.sum() - v[k].sum()) / gain) if gain > 0 else float("nan"),
            "kept_95": [float(q) for q in np.nanpercentile(kept, [2.5, 97.5])]
            if np.isfinite(kept).any()
            else [float("nan")] * 2,
        }
        d = [r[b].get(f"delayed: {k}") for r in rows for b in bases]
        if d[0] is not None:
            out[k]["delayed"] = float(np.sum(d) / (len(bases) * len(rows) * result["shots"]))
    return out


def table(result: dict) -> str:
    """`summarise` as a Markdown table."""
    span = lambda v, form: (  # noqa: E731
        f"[{v[0]:{form}}, {v[1]:{form}}]" if np.isfinite(v).all() else "[not resolved]"
    )
    lines = [
        "| policy | failures | against no delay | hold benefit kept | burst gates delayed |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, s in summarise(result).items():
        kept = "" if k in ("never", "always hold") else f"{s['kept']:.0%} {span(s['kept_95'], '.0%')}"
        if not np.isfinite(s["kept"]):
            kept = ""  # holding always did not help here, so there is no benefit to keep a share of
        late = f"{s['delayed']:.0%}" if "delayed" in s else ""
        lines.append(
            f"| {k} | {s['failures']} | {s['ratio']:.2f} {span(s['ratio_95'], '.2f')} | {kept} | {late} |"
        )
    return "\n".join(lines)


def difference(result: dict, a: str, b: str, reps: int = 20000, seed: int = 1) -> tuple[int, list[float]]:
    """Failures of policy a minus policy b on the same impacts, with a 95% interval over impacts."""
    bases = [x for x in ("Z", "X") if x in result["impacts"][0]]
    d = np.array([sum(r[x][a] - r[x][b] for x in bases) for r in result["impacts"]], float)
    draws = np.random.default_rng(seed).integers(0, len(d), size=(reps, len(d)))
    return int(d.sum()), [float(q) for q in np.percentile(d[draws].sum(1), [2.5, 97.5])]
