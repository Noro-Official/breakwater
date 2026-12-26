"""Burst-aware decoding on a real burst: Google's public 2022 distance-25 repetition-code shots.

    python benchmarks/google_2022_chain/chain.py simulate --out runs/chain_sim     # power, on simulated shots only
    python benchmarks/google_2022_chain/chain.py check ROOT                        # is the archive what we expect?
    python benchmarks/google_2022_chain/chain.py run ROOT --out runs/chain         # the test, once it is registered

ROOT is the unpacked archive of Zenodo record 6804040 (CC BY 4.0). The rules are in protocol.json and are read from there.
`run` refuses to start until the protocol's status is "registered". `check` reads circuits, file sizes and the archive's
README, and no shots.

Why chains cut from the shots. At distance 25 one burst causes a few dozen failures, too few to compare two decoders. A
distance-9 chain cut out of the same shots fails far more often. For a repetition code the cut needs no extra data: a
data qubit's flip is the recorded observable's flip, plus the parity of every detection event of the checks in between.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())


class Chain:
    """A repetition-code circuit seen as a line of checks, so that shorter chains can be cut from its shots."""

    def __init__(self, circuit):
        from breakwater_qec.drop_in import burst_model

        self.circuit, self.model = circuit, burst_model(circuit)
        self._latest: tuple | None = None
        where = {d: tuple(c[:-1]) for d, c in circuit.get_detector_coordinates().items()}
        if len(where) != circuit.num_detectors or circuit.num_observables != 1 or () in where.values():
            raise ValueError("expected one observable, and detector coordinates that end in the round")
        links, ends, last = defaultdict(set), set(), set()
        for _, parts in self._errors(None):
            for dets, flips in parts:
                spots = {where[d] for d in dets}
                if len(spots) > 2:
                    raise ValueError("an error reaches three checks: this is not a repetition code")
                if len(spots) == 2:
                    a, b = spots
                    links[a].add(b), links[b].add(a)
                if len(dets) == 1:
                    ends |= spots
                    if flips:
                        last |= spots
                elif flips:
                    raise ValueError("the observable is not a data qubit at the end of the chain")
        if len(last) != 1:
            raise ValueError("the observable is not a data qubit at the end of the chain")
        order = [last.pop()]
        while True:
            onward = links[order[-1]] - set(order)
            if not onward:
                break
            if len(onward) > 1:
                raise ValueError("the checks do not form a line")
            order.append(onward.pop())
        if len(order) != len(set(where.values())) or not ends <= {order[0], order[-1]}:
            raise ValueError("the checks do not form a line")
        order.reverse()  # check k joins data qubits k and k + 1; the observable is the last data qubit
        self.distance = len(order) + 1
        place = {spot: k for k, spot in enumerate(order)}
        self.check = np.array([place[where[d]] for d in range(circuit.num_detectors)])

    def _errors(self, burst) -> list:
        """Each error's probability and graph-like parts: (detectors, whether the observable flips)."""
        if self._latest is None or self._latest[0] != burst:
            self._latest = (burst, list(self._read(burst)))
        return self._latest[1]

    def _read(self, burst):
        for inst in self.model.detector_error_model(burst).flattened():
            if inst.type != "error":
                continue
            parts, p = [], inst.args_copy()[0]
            for group in inst.target_groups():
                dets = [t.val for t in group if t.is_relative_detector_id()]
                parts.append((dets, sum(t.is_logical_observable_id() for t in group) % 2))
            yield p, parts

    def flips(self, det, obs, qubit: int) -> np.ndarray:
        """Whether data qubit `qubit` ended flipped, in each shot."""
        between = self.check >= qubit
        return (np.asarray(obs).reshape(len(det)).astype(int) + np.asarray(det)[:, between].sum(1)) % 2 == 1

    def cut(self, start: int, distance: int) -> np.ndarray:
        """Detectors of the chain on data qubits start .. start + distance - 1."""
        return np.nonzero((self.check >= start) & (self.check < start + distance - 1))[0]

    def matcher(self, burst, start: int, distance: int):
        """Correlated matching for one cut, whose observable is its last data qubit."""
        import pymatching
        import stim

        keep = self.cut(start, distance)
        new = {int(d): i for i, d in enumerate(keep)}
        beyond = (
            self.check >= start + distance - 1
        )  # checks between the cut's last data qubit and the observable
        merged: dict[str, float] = {}
        for p, parts in self._errors(burst):
            out = []
            for dets, flip in parts:
                inside = [f"D{new[d]}" for d in dets if d in new]
                if (flip + sum(bool(beyond[d]) for d in dets)) % 2:
                    inside.append("L0")
                if any(x[0] == "D" for x in inside):
                    out.append(" ".join(inside))
            if out:
                key = " ^ ".join(out)
                q = merged.get(key, 0.0)
                merged[key] = q + p - 2 * p * q
        lines = [f"error({min(p, 0.5):.17g}) {k}" for k, p in merged.items()]
        lines.append(f"detector D{len(keep) - 1}")
        dem = stim.DetectorErrorModel("\n".join(lines))
        return pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)


def ordinary(det: np.ndarray, rule: dict) -> np.ndarray:
    """Shots to calibrate on, in order: the blocks whose detection rate is nearest the median. Uses no outcomes."""
    size, want = rule["block_shots"], rule["blocks"]
    n = len(det) // size
    rate = det[: n * size].reshape(n, -1).mean(1)
    near = np.sort(np.argsort(np.abs(rate - np.median(rate)), kind="stable")[:want])
    return (near[:, None] * size + np.arange(size)).reshape(-1)


def sign_flip(diff: np.ndarray, draws: int = 100_000, seed: int = 1) -> float:
    """Two-sided p-value for sum(diff) = 0, if each shot's difference could as well have had the other sign."""
    d = diff[diff != 0].astype(float)
    if not len(d):
        return 1.0
    rng, seen, k = np.random.default_rng(seed), abs(d.sum()), 0
    for lo in range(0, draws, 1000):
        signs = rng.integers(0, 2, (min(1000, draws - lo), len(d))) * 2 - 1
        k += int((np.abs(signs @ d) >= seen - 1e-9).sum())
    return (k + 1) / (draws + 1)


class Test:
    """The frozen comparison: correlated PyMatching against the same matching with the burst StreamDecoder found."""

    def __init__(self, circuit, protocol=PROTOCOL):
        import breakwater_qec as bw

        self.rules, self.chain = protocol, Chain(circuit)
        kw = dict(protocol["decoder"]["options"])
        kw["kinds"] = tuple(tuple(k) for k in kw["kinds"])
        self.stream = bw.StreamDecoder(circuit, **kw)
        self._built: dict = {}

    def matcher(self, k: int, start: int, distance: int):
        key = (k, start, distance)
        if key not in self._built:
            burst = self.stream.bursts[k] if k >= 0 else None
            self._built[key] = self.chain.matcher(burst, start, distance)
        return self._built[key]

    def calibrate(self, det) -> None:
        self.stream.calibrate(det[ordinary(det, self.rules["calibration"])])

    def score(self, det, obs, told=None) -> dict:
        """Failures of both decoders. `told`, for simulations, gives the true burst of every shot (or None)."""
        self.stream.reset()
        choice = self.stream.choose(det, offline=self.rules["decoder"]["offline"])
        out: dict = {"shots": len(det), "shots_with_burst_model": int((choice >= 0).sum()), "chains": {}}
        for name in ("primary", *self.rules["secondary"]):
            spec = self.rules["chains"][name]
            d = spec["distance"]
            total = {"matching": 0, "breakwater": 0, "told": 0}
            diff, diff_told = np.zeros(len(det), int), np.zeros(len(det), int)
            for start in spec["starts"]:
                x = det[:, self.chain.cut(start, d)]
                truth = self.chain.flips(det, obs, start + d - 1)
                base = self.matcher(-1, start, d).decode_batch(x).reshape(-1) != truth
                ours = base.copy()
                for k in np.unique(choice[choice >= 0]):
                    rows = np.nonzero(choice == k)[0]
                    ours[rows] = (
                        self.matcher(int(k), start, d).decode_batch(x[rows]).reshape(-1) != truth[rows]
                    )
                total["matching"] += int(base.sum())
                total["breakwater"] += int(ours.sum())
                diff += base.astype(int) - ours
                if told is not None:
                    best = base.copy()
                    for burst, rows in told:
                        m = self.chain.matcher(burst, start, d)
                        best[rows] = m.decode_batch(x[rows]).reshape(-1) != truth[rows]
                    total["told"] += int(best.sum())
                    diff_told += base.astype(int) - best
            p = sign_flip(diff)
            verdict = (
                "no resolved difference"
                if p >= self.rules["alpha"]
                else "fewer"
                if diff.sum() > 0
                else "more"
            )
            row = {
                "distance": d,
                "matching": total["matching"],
                "breakwater": total["breakwater"],
                "p": p,
                "verdict": verdict,
            }
            if told is not None:
                row |= {"told": total["told"], "p_told": sign_flip(diff_told)}
            out["chains"][name] = row
        runs = np.flatnonzero(np.diff(np.r_[False, choice >= 0, False].astype(int))).reshape(-1, 2)
        out["runs_with_burst_model"] = [[int(a), int(b)] for a, b in runs if b - a >= 5]
        return out


# --- simulated shots -------------------------------------------------------------------------------------------------


def folded_chain(noise: float, uneven: float = 0.0, seed: int = 0, side: int = 7):
    """A d = 25, 50-round repetition code whose 49 qubits snake over a 7 x 7 patch. `uneven` varies the noise by qubit."""
    import stim

    d = 25
    base = stim.Circuit.generated(
        "repetition_code:memory", distance=d, rounds=50, after_clifford_depolarization=0.006 * noise,
        before_measure_flip_probability=0.018 * noise, before_round_data_depolarization=0.009 * noise,
    )  # fmt: skip
    out = stim.Circuit()
    for q in range(2 * d - 1):
        row, col = divmod(q, side)
        out.append("QUBIT_COORDS", [q], [col if row % 2 == 0 else side - 1 - col, row])
    if not uneven:
        return out + base
    scale = np.exp(np.random.default_rng(seed).normal(0, uneven, 2 * d - 1))
    for inst in base.flattened():
        if inst.name in ("DEPOLARIZE1", "X_ERROR"):
            for t in inst.targets_copy():
                out.append(inst.name, [t], min(0.5, inst.gate_args_copy()[0] * scale[t.value]))
        else:
            out.append(inst)
    return out


def simulate(args) -> dict:
    """One kind of burst, many times over, on a device noisier and less even than the decoders' model of it."""
    from breakwater_qec.stim_burst import Burst, add_burst

    name, spec, records, seed = args
    sim = PROTOCOL["simulation"]
    rng = np.random.default_rng(seed)
    test = Test(folded_chain(sim["model_noise"]))
    device = folded_chain(sim["device_noise"], sim["uneven"], seed=3)
    quiet = device.compile_detector_sampler(seed=seed).sample(60_000)
    test.calibrate(quiet)
    block, tau, rows = 25, sim["decay_shots"], []
    for _ in range(records):
        x, y = rng.uniform(*sim["impact_between"], 2)
        det, obs, told = [], [], []
        steps = [0.0] * 8 + [
            spec["peak"] * np.exp(-(i + 0.5) * block / tau) for i in range(int(3.5 * tau / block))
        ]
        for i, p in enumerate(steps if spec["peak"] else [0.0] * 800):
            c = device
            if p:
                b = Burst(
                    x=x, y=y, onset=0, length=spec["size"], tau=1e9, p_depol=p, p_meas=p * spec["readout"]
                )
                c = add_burst(device, b)
                told.append((b, np.arange(i * block, (i + 1) * block)))
            s, o = c.compile_detector_sampler(seed=int(rng.integers(2**31))).sample(
                block, separate_observables=True
            )
            det.append(s), obs.append(o)
        rows.append(test.score(np.concatenate(det), np.concatenate(obs), told))
    out = {"burst": name, **spec, "records": records, "shots_with_burst_model": float(np.mean([r["shots_with_burst_model"] / r["shots"] for r in rows])), "chains": {}}  # fmt: skip
    for k in rows[0]["chains"]:
        c = [r["chains"][k] for r in rows]
        out["chains"][k] = {
            "distance": c[0]["distance"],
            **{f"mean_failures_{w}": round(float(np.mean([r[w] for r in c])), 1) for w in ("matching", "breakwater", "told")},
            "share_fewer": round(float(np.mean([r["verdict"] == "fewer" for r in c])), 3),
            "share_more": round(float(np.mean([r["verdict"] == "more" for r in c])), 3),
            "share_fewer_if_told": round(float(np.mean([r["p_told"] < PROTOCOL["alpha"] and r["told"] < r["matching"] for r in c])), 3),
        }  # fmt: skip
    return out


# --- the archive -----------------------------------------------------------------------------------------------------


def folders(root: Path) -> list[Path]:
    want = re.compile(PROTOCOL["data"]["folder_pattern"])
    return sorted({p.parent for p in root.rglob("detection_events.b8") if want.search(p.parent.name)})


def check(root: Path) -> list[Path]:
    """Compare the archive with the protocol, from circuits and file sizes only. Opens no shots."""
    import stim

    found = folders(root)
    for readme in sorted(root.rglob("README*"))[:1]:
        print(f"--- {readme.name}\n{readme.read_text(errors='replace')[:6000]}\n---")
    if not found:
        names = sorted({p.parent.name for p in root.rglob("detection_events.b8")})
        raise SystemExit(
            f"no folder matches {PROTOCOL['data']['folder_pattern']!r}; folders with shots: {names}"
        )
    for f in found:
        c = stim.Circuit.from_file(f / "circuit_noisy.stim")
        chain = Chain(c)
        size = (f / "detection_events.b8").stat().st_size
        each = (c.num_detectors + 7) // 8
        print(
            f"{f.name}: distance {chain.distance}, {c.num_detectors} detectors, {size / each:,.0f} shots, files {sorted(p.name for p in f.iterdir())}"
        )
        if chain.distance != 25 or size % each:
            raise SystemExit(f"{f.name} is not what the protocol describes: stop, and amend the protocol")
    return found


def run(root: Path, out: Path) -> dict:
    import stim

    if PROTOCOL["status"] != "registered":
        raise SystemExit(
            f"the protocol's status is {PROTOCOL['status']!r}, not 'registered': nothing was read"
        )
    results, found = {}, check(root)
    rules = {**PROTOCOL, "alpha": PROTOCOL["alpha"] / len(found)}
    for f in found:
        c = stim.Circuit.from_file(f / "circuit_noisy.stim")
        det = stim.read_shot_data_file(
            path=f / "detection_events.b8", format="b8", num_detectors=c.num_detectors
        )
        flips = sorted(f.glob("obs_flips_actual.*"))[0]
        obs = stim.read_shot_data_file(path=flips, format=flips.suffix[1:], num_observables=1)
        test = Test(c, rules)
        test.calibrate(det)
        results[f.name] = test.score(det, obs)
        print(json.dumps(results[f.name], indent=1), flush=True)
    done = {"protocol": PROTOCOL["id"], "experiments": results}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(done, indent=1) + "\n")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--records", type=int, default=PROTOCOL["simulation"]["records"])
    s.add_argument("--workers", type=int, default=2)
    s.add_argument("--only", help="one burst by name")
    sub.add_parser("check").add_argument("root", type=Path)
    r = sub.add_parser("run")
    r.add_argument("root", type=Path)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.what == "check":
        check(a.root)
    elif a.what == "run":
        run(a.root, a.out)
    else:
        from concurrent.futures import ProcessPoolExecutor

        bursts = PROTOCOL["simulation"]["bursts"]
        jobs = [(k, v, a.records, 100 + i) for i, (k, v) in enumerate(bursts.items()) if a.only in (None, k)]
        a.out.mkdir(parents=True, exist_ok=True)
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for row in ex.map(simulate, jobs):
                rows.append(row)
                print(json.dumps(row), flush=True)
                (a.out / "simulation.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
