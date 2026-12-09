"""Stim memory circuits for any placed CSS code, so layouts can be judged by logical error rate.

`memory_circuit(code, rounds, basis)` builds a quantum memory experiment for a PlacedCode: every qubit
carries its layout position as QUBIT_COORDS, every detector carries (x, y, round), and each logical operator
of the memory basis is an observable. The result works with every Breakwater burst tool (`add_burst`,
`burst_failure`, `diagnose`, `sensitivity`) and with Stim, PyMatching and sinter.

By default each round measures all Z checks, then all X checks, each through an ancilla: correct for any
CSS code, because a Z check and an X check that share qubits never interleave, but deeper than a
hand-scheduled circuit, and with an arbitrary CNOT order that can let hook errors shorten the circuit's
distance. schedule="auto" instead tries interleaved schedules (each check ordering its qubits by one of 8
geometric orders, kept only if every overlapping X and Z check still commute) and sequential ones with
random orders, measures each one's circuit distance with Stim, and keeps the best: on a rotated surface
code this finds hook-safe four-layer schedules of the standard kind.

Noise (`p`, standard circuit-level): DEPOLARIZE2(p) after each CNOT, DEPOLARIZE1(p) on data qubits idling
through a round, X_ERROR(p) (Z_ERROR for X-basis) after each reset, and a flip with probability p before each
measurement. p = 0 gives the noiseless circuit that `sensitivity` and `inject_stream` need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gf2 import logicals
from .layout import PlacedCode


def _layers(edges: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
    """Greedy edge colouring: each layer uses every qubit at most once."""
    layers: list[list[tuple[int, int]]] = []
    busy: list[set[int]] = []
    for a, b in edges:
        for i, used in enumerate(busy):
            if a not in used and b not in used:
                layers[i].append((a, b))
                used.update((a, b))
                break
        else:
            layers.append([(a, b)])
            busy.append({a, b})
    return layers


def _list_schedule(seqs: list[list[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
    """Layers for several checks' CNOT sequences, each kept in its order: every CNOT goes in the first layer
    after its check's previous CNOT where both its qubits are free."""
    layers: list[list[tuple[int, int]]] = []
    busy: list[set[int]] = []
    for seq in seqs:
        t = 0
        for a, b in seq:
            while t < len(busy) and (a in busy[t] or b in busy[t]):
                t += 1
            if t == len(busy):
                layers.append([])
                busy.append(set())
            layers[t].append((a, b))
            busy[t].update((a, b))
            t += 1
    return layers


def _orders(code: PlacedCode, key) -> tuple[list[list[int]], list[list[int]]]:
    """Each check's data qubits sorted by key(dx, dy) of the offset from its ancilla."""
    xy = code.all_xy()
    n, mx = code.n, code.hx.shape[0]

    def one(h, base):
        out = []
        for j in range(h.shape[0]):
            ax, ay = xy[base + j]
            sup = list(np.nonzero(h[j])[0])
            out.append(sorted(sup, key=lambda q: key(xy[q][0] - ax, xy[q][1] - ay) + (int(q),)))
        return out

    return one(code.hx, n), one(code.hz, n + mx)


LEX = [
    (lambda sx, sy, first: lambda dx, dy: (sx * dx, sy * dy) if first == "x" else (sy * dy, sx * dx))(  # noqa: B023 (bound by the call)
        sx, sy, f
    )
    for f in ("x", "y")
    for sx in (1, -1)
    for sy in (1, -1)
]


def _commute_ok(code: PlacedCode, layers, xa: list[int], za: list[int]) -> bool:
    """Interleaved X and Z checks measure correctly only if, for every overlapping pair, the X check acts
    before the Z check on an even number of their shared qubits."""
    when: dict[tuple[int, int], int] = {}
    for t, layer in enumerate(layers):
        for a, b in layer:
            when[(a, b)] = t
    for i in range(code.hx.shape[0]):
        for j in range(code.hz.shape[0]):
            shared = np.nonzero(code.hx[i] & code.hz[j])[0]
            if len(shared) == 0:
                continue
            before = sum(when[(xa[i], int(q))] < when[(int(q), za[j])] for q in shared)
            if before % 2:
                return False
    return True


@dataclass
class Schedule:
    kind: str  # "sequential" (all Z checks, then all X checks) or "interleaved"
    z_layers: list  # sequential: Z-check CNOT layers; interleaved: all CNOT layers
    x_layers: list  # sequential: X-check CNOT layers; interleaved: []
    label: str = ""

    @property
    def depth(self) -> int:
        return len(self.z_layers) + len(self.x_layers)


def schedules(code: PlacedCode, random_orders: int = 8, seed: int = 0) -> list[Schedule]:
    """Candidate CNOT schedules: the plain sequential one, sequential ones with each check's qubits in a
    random order, and interleaved ones from the 8 geometric orders for X and for Z checks (only those that
    pass the commutation check)."""
    n, mx, mz = code.n, code.hx.shape[0], code.hz.shape[0]
    xa = list(range(n, n + mx))
    za = list(range(n + mx, n + mx + mz))
    out = [
        Schedule(
            "sequential",
            _layers([(int(q), za[j]) for j in range(mz) for q in np.nonzero(code.hz[j])[0]]),
            _layers([(xa[j], int(q)) for j in range(mx) for q in np.nonzero(code.hx[j])[0]]),
            "sequential",
        )
    ]
    rng = np.random.default_rng(seed)
    for k in range(random_orders):
        zs = [[(int(q), za[j]) for q in rng.permutation(np.nonzero(code.hz[j])[0])] for j in range(mz)]
        xs = [[(xa[j], int(q)) for q in rng.permutation(np.nonzero(code.hx[j])[0])] for j in range(mx)]
        out.append(Schedule("sequential", _list_schedule(zs), _list_schedule(xs), f"sequential random {k}"))
    xy = code.all_xy()

    def slots(h, base, key, anc, data_first):
        """Each check's CNOTs with a slot: the position of their offset in the code-wide order of offsets,
        so a check missing a direction (a boundary check) idles in that direction's layer."""
        offs = {}
        for c in range(h.shape[0]):
            ax, ay = xy[base + c]
            for q in np.nonzero(h[c])[0]:
                offs[(c, int(q))] = (round(float(xy[q][0] - ax), 9), round(float(xy[q][1] - ay), 9))
        rank = {o: r for r, o in enumerate(sorted(set(offs.values()), key=lambda o: key(*o)))}
        out = []
        for (c, q), o in offs.items():
            out.append((rank[o], (int(q), anc[c]) if data_first else (anc[c], int(q)), c))
        return out

    for i, kx in enumerate(LEX):
        for j, kz in enumerate(LEX):
            items = slots(code.hx, n, kx, xa, False) + [
                (r, e, c + mx) for r, e, c in slots(code.hz, n + mx, kz, za, True)
            ]
            items.sort(key=lambda t: (t[0], t[2], t[1]))
            layers: list = []
            busy: list = []
            last: dict = {}
            for r, (a, b), c in items:
                t = max(r, last.get(c, -1) + 1)
                while t < len(busy) and (a in busy[t] or b in busy[t]):
                    t += 1
                while t >= len(busy):
                    layers.append([])
                    busy.append(set())
                layers[t].append((a, b))
                busy[t].update((a, b))
                last[c] = t
            layers = [layer for layer in layers if layer]
            if _commute_ok(code, layers, xa, za):
                out.append(Schedule("interleaved", layers, [], f"interleaved X{i} Z{j}"))
    return out


def circuit_distance(circuit) -> int | None:
    """Fewest errors that flip an observable without any detector: Stim's graphlike search when the error
    model decomposes, otherwise a bounded hyperedge search; None if neither finishes."""
    try:
        return len(circuit.shortest_graphlike_error(ignore_ungraphlike_errors=False))
    except ValueError:
        pass
    try:
        return len(
            circuit.search_for_undetectable_logical_errors(
                dont_explore_detection_event_sets_with_size_above=4,
                dont_explore_edges_with_degree_above=4,
                dont_explore_edges_increasing_symptom_degree=False,
                canonicalize_circuit_errors=True,
            )
        )
    except ValueError:
        return None


def memory_circuit(
    code: PlacedCode,
    rounds: int,
    basis: str = "Z",
    p: float = 1e-3,
    schedule="sequential",
    seed: int = 0,
    info: dict | None = None,
):
    """A `rounds`-round memory experiment in `basis` ("Z" or "X") for `code`. Qubits are numbered data
    0..n-1, then X-check ancillas, then Z-check ancillas, at their layout positions.

    schedule: "sequential" (all Z checks, then all X checks: valid for any CSS code); a Schedule; or "auto",
    which builds every candidate from `schedules`, measures each one's circuit distance (at p = 1e-3 if p is
    0), and keeps the largest, then the shallowest. Pass a dict as `info` to receive the choice: schedule,
    depth, distance, and the candidates tried."""
    if isinstance(schedule, str) and schedule == "auto":
        cands = schedules(code, seed=seed)
        best = None
        tried = []
        for sc in cands:
            try:
                c = _build(code, rounds, basis, p or 1e-3, sc)
                c.detector_error_model(decompose_errors=False)
            except ValueError:
                continue
            dist = circuit_distance(c)
            tried.append({"label": sc.label, "depth": sc.depth, "distance": dist})
            key = (dist if dist is not None else -1, -sc.depth)
            if best is None or key > best[0]:
                best = (key, sc, dist)
        if best is None:
            raise ValueError("no candidate schedule produced a valid circuit")
        schedule = best[1]
        if info is not None:
            info.update(schedule=schedule.label, depth=schedule.depth, distance=best[2], tried=tried)
    elif isinstance(schedule, str):
        if schedule != "sequential":
            raise ValueError('schedule must be "sequential", "auto" or a Schedule')
        schedule = schedules(code, random_orders=0)[0]
        if info is not None:
            info.update(schedule=schedule.label, depth=schedule.depth)
    return _build(code, rounds, basis, p, schedule)


def _build(code: PlacedCode, rounds: int, basis: str, p: float, sched: Schedule):
    import stim

    if basis not in ("Z", "X"):
        raise ValueError('basis must be "Z" or "X"')
    if not (isinstance(rounds, int) and rounds >= 1):
        raise ValueError("rounds must be a positive integer")
    if not 0 <= p < 0.5:
        raise ValueError("p must be in [0, 0.5)")
    n, mx, mz = code.n, code.hx.shape[0], code.hz.shape[0]
    xa = list(range(n, n + mx))
    za = list(range(n + mx, n + mx + mz))
    data = list(range(n))
    xy = code.all_xy()
    lx, lz = logicals(code.hx, code.hz)
    obs = lz if basis == "Z" else lx
    if not len(obs):
        raise ValueError(f"{code.name} encodes no logical qubit")
    zl, xl = sched.z_layers, sched.x_layers
    m = mz + mx
    reset_err = "X_ERROR" if basis == "Z" else "Z_ERROR"

    def noisy(c, name, targets, err=None):
        if p and err == "before":
            c.append("X_ERROR" if name in ("M", "MR") else "Z_ERROR", targets, p)
        c.append(name, targets)

    def body(c):
        c.append("TICK")
        if p:
            c.append("DEPOLARIZE1", data, p)
        if sched.kind == "interleaved":
            # same ancilla conventions as the sequential schedule (Z ancillas in |0>, X ancillas in |+>);
            # only the CNOT layers differ, X and Z checks sharing them
            for layer in zl:
                c.append("CX", [q for e in layer for q in e])
                if p:
                    c.append("DEPOLARIZE2", [q for e in layer for q in e], p)
                c.append("TICK")
            noisy(c, "MR", za, "before")
            noisy(c, "MRX", xa, "before")
            if p:
                c.append("X_ERROR", za, p)
                c.append("Z_ERROR", xa, p)
            return
        for layer in zl:
            c.append("CX", [q for e in layer for q in e])
            if p:
                c.append("DEPOLARIZE2", [q for e in layer for q in e], p)
            c.append("TICK")
        noisy(c, "MR", za, "before")
        if p:
            c.append("X_ERROR", za, p)
        c.append("TICK")
        for layer in xl:
            c.append("CX", [q for e in layer for q in e])
            if p:
                c.append("DEPOLARIZE2", [q for e in layer for q in e], p)
            c.append("TICK")
        noisy(c, "MRX", xa, "before")
        if p:
            c.append("Z_ERROR", xa, p)

    def dets(c, first: bool):
        for j in range(mz):
            x, y = xy[za[j]]
            if first:
                if basis == "Z":
                    c.append("DETECTOR", [stim.target_rec(-m + j)], [x, y, 0])
            else:
                c.append("DETECTOR", [stim.target_rec(-m + j), stim.target_rec(-2 * m + j)], [x, y, 0])
        for j in range(mx):
            x, y = xy[xa[j]]
            if first:
                if basis == "X":
                    c.append("DETECTOR", [stim.target_rec(-m + mz + j)], [x, y, 0])
            else:
                c.append(
                    "DETECTOR", [stim.target_rec(-m + mz + j), stim.target_rec(-2 * m + mz + j)], [x, y, 0]
                )

    c = stim.Circuit()
    for q in range(n + mx + mz):
        c.append("QUBIT_COORDS", [q], [float(xy[q][0]), float(xy[q][1])])
    c.append("R" if basis == "Z" else "RX", data)
    c.append("R", za)
    c.append("RX", xa)
    if p:
        c.append(reset_err, data, p)
        c.append("X_ERROR", za, p)
        c.append("Z_ERROR", xa, p)
    body(c)
    dets(c, first=True)
    if rounds > 1:
        rep = stim.Circuit()
        body(rep)
        rep.append("SHIFT_COORDS", [], [0, 0, 1])
        dets(rep, first=False)
        c.append(stim.CircuitRepeatBlock(rounds - 1, rep))
    c.append("TICK")
    if p:
        c.append("X_ERROR" if basis == "Z" else "Z_ERROR", data, p)
    c.append("M" if basis == "Z" else "MX", data)
    checks, anc, off = (code.hz, za, 0) if basis == "Z" else (code.hx, xa, mz)
    for j in range(checks.shape[0]):
        x, y = xy[anc[j]]
        recs = [stim.target_rec(-n + int(q)) for q in np.nonzero(checks[j])[0]]
        c.append("DETECTOR", recs + [stim.target_rec(-n - m + off + j)], [x, y, 1])
    for i, op in enumerate(obs):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n + int(q)) for q in np.nonzero(op)[0]], [i])
    return c
