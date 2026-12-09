"""M3: the second-operation study on PACER's three-patch chain (two sequential ZZ merges) at d = 9.

The operation is `pacer_chain_surgery` from the pinned simulator, as used by `scripts/pacer_three_patch.py`:
P0 | P1 | P2 stacked along y, merge interface 0, split, gap, merge interface 1, split. Both merges measure Z,
so the typed rule protects Z checks near each seam, and P1 is exposed from both sides at different times.
The chain was benchmarked in October 2026 against PACER's earlier allocation rules; the typed band was
defined later, on the CNOT, and was never tuned on the chain.

Everything else is PACER-P1 unchanged: SI1000 background p = 1e-3, the frozen burst bridge and readout
adapter (via the frozen `p1core`), impacts uniform over the site bounding box + 1.15 mm, energies
log-uniform on the P1 range, kappa = 0.5, events stratified by total dose as in the frozen campaign, and the
D0 (background) and F (event-informed, oracle) decoders. The chain's own chip geometry
(`pacer_three_patch.geometry`, 30 mm wide) replaces the CNOT's square chip.

Arms share each event, onset and trajectory seed (common random numbers). All weak-ancilla layouts have
the memory rule's budget (30% of each patch's ancillas, the rule's 22:29 Z:X split); the typed and shallow
layouts move the memory rule's weak sites out of their band to the memory rule's next donors, so budgets
are identical by construction. Universal protection (no weak ancilla) is the reference.

Outcomes per shot are encoded in the 4-bin histogram Breakwater stores: bit 0 = any declared output
wrong, bit 1 = a reported parity (m0 or m1) wrong, which implies bit 0. So the `any` and `obs0` endpoints
are both "any output wrong", and `obs1` is "a reported parity wrong" (Z basis only).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "1")

import numpy as np  # noqa: E402

NP = 3
STRATA_Q = (0.95, 0.80)

# Programs on the same three-patch chip, for the M4 fabricate-once study. Every program merges each interface
# exactly once (the chain's X-basis observable is defined only then); they differ in order and timing.
# Values are (order of interfaces, rounds per merge as a multiple of d, gap rounds between merges or None = t_merge).
PROGRAMS = {
    "m3": ((0, 1), 1, None),  # the M3 operation: interface 0, gap, interface 1
    "reversed": ((1, 0), 1, None),  # interface 1 first
    "back_to_back": ((0, 1), 1, 1),  # a single split round between the merges
    "long_merges": ((0, 1), 2, None),  # merges of 2d rounds
}


def program_phases(d: int, sch: dict, program: str = "m3") -> list:
    """One entry per syndrome round, as pacer_chain_surgery expects: None (split) or the merged interface."""
    order, tm_mult, gap = PROGRAMS[program]
    tm = int(sch["t_merge"]) * int(tm_mult)
    g = tm if gap is None else int(gap)
    if g < 1:
        raise ValueError("two merges need at least one split round between them")
    out: list[int | None] = [None] * int(sch["pre"])
    for i, k in enumerate(order):
        if i:
            out += [None] * g
        out += [k] * tm
    return out + [None] * int(sch["post"])


def merge_windows_of(phases: list) -> dict:
    """{interface: (start, stop)} rounds of each merge in a phase list."""
    out: dict = {}
    for r, k in enumerate(phases):
        if k is not None:
            a, _b = out.get(k, (r, r))
            out[k] = (a, r + 1)
    return out


class Chain:
    """The chain workload bound to a prepared frozen simulator (`regenerate.prepare_simulator`)."""

    def __init__(self, env, d: int, schedule: dict, cache_dir: str | Path, program: str = "m3"):
        if not env.ok:
            raise RuntimeError("; ".join(env.failures))
        self.p = env.p1core
        from src.analysis import pacer_chain_surgery as cs  # noqa: PLC0415
        from src.analysis import pacer_lattice_surgery as ls

        from scripts import pacer_three_patch as tp  # type: ignore[attr-defined]  # noqa: PLC0415  (pinned simulator)

        self.tp, self.cs, self.ls = tp, cs, ls
        self.d = int(d)
        self.sch = {k: int(schedule[k]) for k in ("pre", "t_merge", "gap", "post")}
        if self.sch["t_merge"] != self.d:
            raise ValueError("pacer_three_patch.prepared fixes t_merge = d")
        if program not in PROGRAMS:
            raise KeyError(program)
        self.program = program
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self._c: dict = {}

    # ------------------------------------------------------------------ schedule and circuits
    def phases(self) -> list:
        return program_phases(self.d, self.sch, self.program)

    def merge_windows(self) -> dict:
        return merge_windows_of(self.phases())

    def onset_window(self) -> tuple[int, int]:
        """Bursts may begin in any round from 0 up to the last round of the last merge (as P1)."""
        return 0, max(b for _a, b in self.merge_windows().values()) - 1

    def onset_of(self, u: float) -> int:
        lo, hi = self.onset_window()
        return int(lo + min(int(u * (hi - lo + 1)), hi - lo))

    def prepared(self, basis: str) -> dict:
        """`pacer_three_patch.prepared` for this program's phase list (same body, any program)."""
        key = ("prep", basis)
        if key not in self._c:
            from src.analysis import pacer_bridge_v1_qec as qec  # noqa: PLC0415
            from src.analysis import pacer_continuous as pc
            from src.analysis import pacer_surgery_continuous as sx

            ph = self.phases()
            P_BG = self.tp.P_BG
            cc = self.cs.chain_circuit(self.d, NP, basis, ph)
            tpl = self.cs.template_chain(self.d, NP, basis, ph, P_BG)
            ch, gr, rid = pc.split_rounds(tpl)
            R = len(ph)
            if max(rid) != R:
                raise AssertionError("slot rounds do not end at the final data measurement")
            bg = self.cs.noisy_chain(self.d, NP, basis, ph, P_BG)
            if bg.num_detectors != tpl.num_detectors or bg.num_measurements != tpl.num_measurements:
                raise AssertionError("template and background circuit disagree")
            fixed = self.ls.matcher_for(bg)
            self._c[key] = {
                "layout": cc.layout,
                "chunks": ch,
                "groups": gr,
                "rid": rid,
                "R": R,
                "phases": ph,
                "records": sx.record_map(tpl, cc.layout),
                "observables": cc.observables,
                "detector_phase": cc.detector_phase,
                "background": bg,
                "fixed": fixed,
                "fmask": qec.observable_support_mask(fixed),
                "template": tpl,
                "mode": basis,
                "d": self.d,
                "sch": dict(self.sch),
                "program": self.program,
            }
        return self._c[key]

    def worker_setup(self, basis: str) -> tuple:
        key = ("ws", basis)
        if key not in self._c:
            from src.analysis import pacer_fast_calibrated as fc  # noqa: PLC0415
            from src.analysis import pacer_fast_runtime as fr

            P = self.prepared(basis)
            s = self.sch
            f = (
                self.cache
                / f"fast_chain{NP}_{self.program}_{basis}_d{self.d}_pre{s['pre']}_tm{s['t_merge']}_gap{s['gap']}_post{s['post']}.pkl"
            )
            if f.exists():
                C = pickle.loads(f.read_bytes())
            else:
                clean = self.cs.template_chain(self.d, NP, basis, P["phases"], 0.0)
                C = fc.build(P, clean)
                tmp = f.with_suffix(f".tmp{os.getpid()}")
                tmp.write_bytes(pickle.dumps(C))
                tmp.replace(f)
            self._c[key] = (P, C, fr.fill_tables(P, C))
        return self._c[key]

    # ------------------------------------------------------------------ geometry and events
    def geometry(self) -> dict:
        return self.tp.geometry(self.d)

    def impact_box(self) -> tuple:
        G = self.geometry()
        m = self.p.IMPACT_MARGIN_MM
        lo = np.maximum(G["pos"].min(0) - m, 0.0)
        hi = np.minimum(G["pos"].max(0) + m, np.array(G["chip"], float))
        return lo, hi

    def deliver(self, pos: np.ndarray, energy: np.ndarray) -> np.ndarray:
        """Per-site dose, exactly as the frozen campaign's `_deliver` at footprint 1, on the chain's chip."""
        G = self.geometry()
        ph = self.p.physics()
        Wx, Wy = G["chip"]
        cell = float(ph["config"]["design_study"]["cell_mm"])
        pref, used = ph["params_ref"], ph["pstar"]
        x_ref = (
            self.ls.rect_phonon_delivery(
                Wx, Wy, cell, pref, pos, G["pos"], base_loss_hz=pref.flipchip_loss_hz
            )
            * energy[:, None]
            * pref.generation_scale
        )
        x0 = (
            self.ls.rect_phonon_delivery(
                Wx, Wy, cell, used, pos, G["pos"], base_loss_hz=used.flipchip_loss_hz
            )
            * energy[:, None]
            * used.generation_scale
        )
        return x0 * (x_ref.sum(1) / np.maximum(x0.sum(1), 1e-300))[:, None]

    def build_events(
        self, pool_seed: int, n_pool: int, alloc: tuple, out: str | Path, chunk: int = 500
    ) -> Path:
        """The frozen campaign's stratified event bank (`campaign.build_events`), on the chain's chip."""
        out = Path(out)
        if out.exists():
            return out
        rng = np.random.default_rng(int(pool_seed))
        lo, hi = self.impact_box()
        pos = rng.uniform(lo, hi, size=(int(n_pool), 2))
        ds = self.p.physics()["config"]["design_study"]
        e_lo, e_hi = (0.01 * float(v) for v in ds["energy_keV"])
        energy = np.exp(rng.uniform(np.log(e_lo), np.log(e_hi), size=int(n_pool)))
        u_onset = rng.random(int(n_pool))
        dose = np.concatenate(
            [self.deliver(pos[k : k + chunk], energy[k : k + chunk]).sum(1) for k in range(0, n_pool, chunk)]
        )
        q1, q2 = np.quantile(dose, STRATA_Q[0]), np.quantile(dose, STRATA_Q[1])
        stratum = np.where(dose >= q1, 0, np.where(dose >= q2, 1, 2))
        counts = np.bincount(stratum, minlength=3)
        sel_rng = np.random.default_rng(int(pool_seed) + 1)
        sel = np.concatenate(
            [
                np.sort(sel_rng.choice(np.nonzero(stratum == h)[0], size=int(alloc[h]), replace=False))
                for h in range(3)
            ]
        )
        x0 = np.concatenate(
            [
                self.deliver(pos[sel[k : k + chunk]], energy[sel[k : k + chunk]])
                for k in range(0, len(sel), chunk)
            ]
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npz")
        np.savez_compressed(
            tmp,
            xy=pos[sel],
            energy_keV=energy[sel],
            u_onset=u_onset[sel],
            stratum=stratum[sel],
            pool_counts=counts,
            pool_index=sel,
            dose=dose[sel],
            footprints=np.array([1.0]),
            x0_fp1=x0,
        )
        tmp.replace(out)
        return out

    # ------------------------------------------------------------------ layouts
    def memory_counts(self, weak_fraction: float) -> dict:
        per = int(round(weak_fraction * (self.d * self.d - 1)))
        z = int(round(22 * per / 51))
        return {"Z": z, "X": per - z}

    def mask_memory(self, weak_fraction: float) -> np.ndarray:
        c = self.memory_counts(weak_fraction)
        return self.tp.mask_memory(self.d, total_weak=NP * (c["Z"] + c["X"]))

    def donor_rank(self) -> np.ndarray:
        return np.asarray(self.tp.donor_rank(self.d), float)

    def typed_depth(self) -> np.ndarray:
        """Per site: steps from the new seam checks of either merge through Z checks sharing a data qubit,
        minimised over the two merges (p1core.typed_depth with the chain's tables; both merges measure Z).
        99 for Z checks no merge reaches, -1 for data, X checks and seam-only sites."""
        lay = self.geometry()["layout"]
        sites = list(lay.site_ids)
        st = lay.stabilizers
        best = {q: 99 for q in sites if lay.role[q] == "Z-anc" and q not in lay.seam_only}
        for table in ("m0", "m1"):
            chk = {a: set(s) for a, (t, s) in st[table].items() if t == "Z"}
            byq: dict = {}
            for a, s in chk.items():
                for q in s:
                    byq.setdefault(q, []).append(a)
            dist = {a: 0 for a in chk if a not in st["split"]}
            dq = deque(dist)
            while dq:
                a = dq.popleft()
                for q in chk[a]:
                    for b in byq[q]:
                        if b not in dist:
                            dist[b] = dist[a] + 1
                            dq.append(b)
            for q in best:
                best[q] = min(best[q], dist.get(q, 99))
        return np.array([best.get(q, -1) for q in sites], float)

    def seam_distance(self) -> np.ndarray:
        """Lattice distance of each site to the nearest seam row among the seams adjacent to its patch."""
        G = self.geometry()
        c, reg = G["coords"], G["region"]
        step = 2 * self.d + 2
        out = np.full(len(c), np.inf)
        for k in range(NP - 1):
            y = k * step + 2 * self.d + 1
            near = np.isin(reg, (f"P{k}", f"P{k + 1}", "seam"))
            out = np.where(near, np.minimum(out, np.abs(c[:, 1] - y)), out)
        return out

    def _relocate(self, mem: np.ndarray, band: np.ndarray, what: str) -> np.ndarray:
        """p1core._relocate on the chain: weak sites inside the band move to the memory rule's next donors."""
        G = self.geometry()
        rank = self.donor_rank()
        out = mem.copy()
        for t in ("Z", "X"):
            typ = G["role"] == f"{t}-anc"
            take = np.nonzero(mem & typ & band)[0]
            out[take] = False
            cand = [
                int(i)
                for i in np.argsort(rank, kind="stable")
                if typ[i] and np.isfinite(rank[i]) and not mem[i] and not band[i]
            ]
            if len(cand) < len(take):
                raise ValueError(f"{what} infeasible for {t}: {len(take)} to move, {len(cand)} donors")
            out[cand[: len(take)]] = True
        assert out.sum() == mem.sum()
        return out

    def mask_typed(self, weak_fraction: float, w: int) -> np.ndarray:
        td = self.typed_depth()
        band = (td >= 0) & (td <= w)
        return self._relocate(self.mask_memory(weak_fraction), band, f"typed band w={w}")

    def mask_blind(self, weak_fraction: float, band_lattice_units: int) -> np.ndarray:
        G = self.geometry()
        band = (self.seam_distance() <= band_lattice_units) & (G["role"] != "data") & ~G["seam"]
        return self._relocate(self.mask_memory(weak_fraction), band, f"type-blind band {band_lattice_units}")

    def masks(self, protocol: dict) -> dict[str, np.ndarray]:
        lay = protocol["layouts"]
        wf = float(lay["weak_fraction"])
        out = {
            "memory": self.mask_memory(wf),
            "typed": self.mask_typed(wf, int(lay["typed_w"])),
            "shallow": self.mask_blind(wf, int(lay["shallow_band"])),
            "universal": np.zeros(len(self.geometry()["role"]), bool),
        }
        return {a: out[a] for a in protocol["arms"]}

    # ------------------------------------------------------------------ trajectories
    def channels(self, P: dict, x0, weak: np.ndarray, onset: int) -> tuple:
        """The frozen p1core.channels with the chain's data-qubit count (p1core.design reads the CNOT geometry):
        weak sites get WEAK_GAP_HZ, protected ancillas and all data STRONG_GAP_HZ, base trapping everywhere."""
        from src.analysis import pacer_continuous as pc  # noqa: PLC0415

        lay = P["layout"]
        nd = len(lay.data_ids)
        gaps = np.where(np.asarray(weak, bool), self.p.WEAK_GAP_HZ, self.p.STRONG_GAP_HZ).astype(float)
        gaps[:nd] = self.p.STRONG_GAP_HZ
        des = {"gaps": gaps, "traps": np.full(len(gaps), self.p.physics()["pstar"].trapping_hz)}
        return pc.trajectory_channels(
            np.asarray(x0, float), des, self.p.physics()["pstar"], lay, self.p.adapter(), P["R"], int(onset)
        )

    def run_trajectories(
        self, P, C, FT, ch, shots: int, seed: int, decoders=("D0", "F"), estimates: dict | None = None
    ) -> dict:
        """p1core.run_trajectories with the chain's outcome encoding (module docstring).

        `estimates` maps extra decoder names to channel tuples computed from an estimated event (the M4
        sensing study): such a decoder is F built from the estimate instead of the realised event."""
        from src.analysis import pacer_fast_calibrated as fc  # noqa: PLC0415
        from src.analysis import pacer_fast_runtime as fr
        from src.analysis import pacer_surgery_continuous as sx

        gd, qd, ga, qa, pr, e0, e1 = ch
        circ = fr.fast_fill(P, C, FT, gd, qd, ga, qa, pr)
        full, obs, _y = sx.sample(circ, shots, seed, P["records"], e0, e1)
        det = full & P["fmask"][None, :] if P["fmask"] is not None else full
        pm = 0.5 * (e0 + e1)
        out, wrong = {}, {}
        for name in decoders:
            if name == "D0":
                pred = P["fixed"].decode_batch(det)
            elif name == "F":
                pred = fc.matcher(C, gd, qd, ga, qa, pr, pm).decode_batch(det)
            elif estimates and name in estimates:
                egd, eqd, ega, eqa, epr, ee0, ee1 = estimates[name]
                pred = fc.matcher(C, egd, eqd, ega, eqa, epr, 0.5 * (ee0 + ee1)).decode_batch(det)
            else:
                raise ValueError(name)
            f = pred != obs
            anyw = f.any(1)
            par = f[:, :2].any(1) if P["mode"] == "Z" else np.zeros(len(f), bool)
            out[name] = np.bincount(anyw.astype(int) + 2 * par.astype(int), minlength=4).astype(int).tolist()
            wrong[name] = anyw
        # joint 'any wrong' tables of every decoder against the first, for paired decoder contrasts
        first = decoders[0]
        self.last_joint = {
            f"{first}|{n}": np.bincount(wrong[first].astype(int) + 2 * wrong[n].astype(int), minlength=4)
            .astype(int)
            .tolist()
            for n in decoders[1:]
        }
        return out

    def quiet(self, basis: str, shots: int, seed: int, block: int = 65536) -> dict:
        """Burst-free failures under D0 (the quiet baseline; layouts and decoders coincide without a burst)."""
        P = self.prepared(basis)
        sampler = P["background"].compile_detector_sampler(seed=int(seed))
        fails = done = 0
        while done < shots:
            n = min(block, shots - done)
            det, obs = sampler.sample(n, separate_observables=True)
            d2 = det & P["fmask"][None, :] if P["fmask"] is not None else det
            fails += int((P["fixed"].decode_batch(d2) != obs).any(1).sum())
            done += n
        return {"basis": basis, "shots": int(shots), "fails": fails, "seed": int(seed)}


def mask_hash(w: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(np.asarray(w, bool)).tobytes()).hexdigest()[:16]


def task_seed(base: int, *parts) -> int:
    h = hashlib.sha256(json.dumps([int(base)] + [str(p) for p in parts]).encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x3FFFFFFF


def run_block(
    chain: Chain, protocol: dict, masks: dict, events: dict, items: list[int], basis: str
) -> list[dict]:
    """Every arm for the listed events in one basis; arms share each event's onset and trajectory seed."""
    P, C, FT = chain.worker_setup(basis)
    rows = []
    for e in items:
        onset = chain.onset_of(float(events["u_onset"][e]))
        seed = task_seed(protocol["seed_base"], e, basis)
        for arm, weak in masks.items():
            t = time.perf_counter()
            ch = chain.channels(P, events["x0_fp1"][e], weak, onset)
            hist = chain.run_trajectories(
                P, C, FT, ch, int(protocol["shots"]), seed, tuple(protocol["decoders"])
            )
            rows.append(
                {
                    "arm": arm,
                    "e": int(e),
                    "mode": basis,
                    "shots": int(protocol["shots"]),
                    "onset": onset,
                    "hist": hist,
                    "joint": chain.last_joint,
                    "sec": time.perf_counter() - t,
                }
            )
    return rows


def describe_masks(chain: Chain, masks: dict) -> dict:
    G = chain.geometry()
    out = {}
    for arm, w in masks.items():
        reg = {r: int((w & (G["region"] == r)).sum()) for r in ("P0", "P1", "P2")}
        out[arm] = {
            "hash": mask_hash(w),
            "weak": int(w.sum()),
            "weak_Z": int((w & (G["role"] == "Z-anc")).sum()),
            "weak_X": int((w & (G["role"] == "X-anc")).sum()),
            "weak_by_patch": reg,
        }
    return out


def impact_summary(chain: Chain) -> dict:
    G = chain.geometry()
    lo, hi = chain.impact_box()
    return {
        "sites": int(len(G["role"])),
        "chip_mm": [float(v) for v in G["chip"]],
        "impact_box_mm": [lo.tolist(), hi.tolist()],
        "unit_mm": float(G.get("unit_mm", math.nan)),
    }


__all__ = ["Chain", "run_block", "describe_masks", "impact_summary", "mask_hash", "task_seed", "replace"]
