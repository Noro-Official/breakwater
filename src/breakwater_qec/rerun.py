"""Targeted reruns of archived study arms through the native simulator.

The first use is the five-round duration cap of the regime cohort (Fig. 5c). There the archived shallow /
typed ratio, 0.60, is resolved only when shot noise inside each event is ignored. Settling it needs more
events and more shots per event. This module rebuilds the regime layouts from the frozen recipes, checks
their recorded hashes, and runs the capped arms with the frozen campaign code.

The pilot (`pilot`) reruns a few archived events at a larger shot count to measure the cost per task on the
machine that will run the full study. Its failure counts are informational only; the confirmatory study
uses a fresh, independent event pool so that the events which suggested the reversal are not reused.
"""

from __future__ import annotations

import json
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from breakwater_qec.regenerate import prepare_simulator

D = 9
WEAK_FRACTION = 0.3
REGIME_SEED = 76002
# Recorded hashes of the regime cohort's layouts (p1_archive/regime/study.json, rs1|*).
REGIME_MASK_HASHES = {
    "typed_paper": "feb78d5b7189d641",
    "shallow": "d8ba0ac6af1b5bce",
    "memory": "01c87f87819dcfe9",
}


def regime_masks(p, cp) -> dict[str, list[int]]:
    """Weak-site lists of the regime layouts, rebuilt from p1core's recipes at weak fraction 0.3."""
    import numpy as np  # noqa: PLC0415

    eligible = int(p.eligible(D).sum())
    return {
        "typed_paper": np.nonzero(p.mask_typed(D, (eligible - 168) / eligible, 5))[0].tolist(),
        "shallow": np.nonzero(p.mask_blind(D, WEAK_FRACTION, int(round(6 * D / 13))))[0].tolist(),
        "memory": np.nonzero(p.mask_memory(D, WEAK_FRACTION))[0].tolist(),
    }


@dataclass
class TaskRow:
    arm: str
    event: int
    mode: str
    shots: int
    hist: dict[str, list[int]]
    seconds: float


@dataclass
class RerunResult:
    study: str
    duration: int | None
    shots: int
    decoders: list[str]
    seed_base: int
    events_file: str
    items: list[int]
    mask_hashes_ok: bool
    rows: list[TaskRow]
    failures: list[str] = field(default_factory=list)
    environment: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def run_capped_arms(
    count_sweep_dir: str | Path,
    simulator_root: str | Path,
    events_file: str | Path,
    items: list[int],
    *,
    arms=("shallow", "typed_paper", "memory"),
    duration: int | None = 5,
    shots: int = 4096,
    decoders=("D0", "F"),
    seed_base: int = REGIME_SEED,
    study: str = "regime_dur5_rerun",
    log=print,
) -> RerunResult:
    """Runs each arm with the burst capped at `duration` rounds after onset, for the listed events, both modes."""
    t0 = time.perf_counter()
    env = prepare_simulator(count_sweep_dir, simulator_root)
    result = RerunResult(
        study,
        duration,
        shots,
        list(decoders),
        seed_base,
        Path(events_file).name,
        list(items),
        False,
        [],
        list(env.failures),
    )
    if not env.ok:
        return result
    p, cp = env.p1core, env.campaign
    local_events = env.work / Path(events_file).name
    shutil.copy2(events_file, local_events)
    masks = regime_masks(p, cp)
    ok = True
    for name in arms:
        got = p.mask_hash(cp._mk(D, masks[name]))
        if got != REGIME_MASK_HASHES[name]:
            result.failures.append(
                f"{name}: mask hash {got} differs from recorded {REGIME_MASK_HASHES[name]}"
            )
            ok = False
    result.mask_hashes_ok = ok
    if not ok:
        return result
    for name in arms:
        group = {"mask": masks[name], "tm": D, "footprint": 1.0, "gap": p.STRONG_GAP_HZ}
        tag = f"dur{duration}|{name}" if duration else f"rs1|{name}"
        cond = {"name": tag, "mask_name": tag, "tm": D}
        if duration:
            cond["duration"] = int(duration)
        for mode in ("Z", "X"):
            tb = time.perf_counter()
            out = cp.block(
                (
                    study,
                    str(local_events),
                    D,
                    mode,
                    group,
                    [cond],
                    list(items),
                    int(shots),
                    tuple(decoders),
                    int(seed_base),
                )
            )
            per = (time.perf_counter() - tb) / max(1, len(out["rows"]))
            for row in out["rows"]:
                result.rows.append(
                    TaskRow(
                        name,
                        int(row["e"]),
                        mode,
                        int(row["shots"]),
                        {k: [int(x) for x in v] for k, v in row["hist"].items()},
                        per,
                    )
                )
            log(f"  {tag} {mode}: {len(out['rows'])} tasks, {per:.1f} s per task")
    import numpy as np  # noqa: PLC0415
    import pymatching  # noqa: PLC0415
    import stim  # noqa: PLC0415

    result.environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "stim": stim.__version__,
        "pymatching": pymatching.__version__,
    }
    result.seconds = time.perf_counter() - t0
    return result


def pilot(
    archive: Path, simulator_root: str | Path, *, n_events: int = 8, shots: int = 4096, log=print
) -> RerunResult:
    """Cost pilot on the first `n_events` top-stratum events of the archived regime bank."""
    import numpy as np  # noqa: PLC0415

    study = json.loads((archive / "regime" / "study.json").read_text())
    events_file = archive / "events" / study["events_file"]
    with np.load(events_file) as z:
        items = [int(e) for e in np.nonzero(z["stratum"] == 0)[0][:n_events]]
    log(
        f"pilot: events {items}, {shots} shots, arms shallow/typed_paper/memory, duration cap 5, decoders D0 and F"
    )
    return run_capped_arms(
        archive.parent / "count_sweep",
        simulator_root,
        events_file,
        items,
        shots=shots,
        study="regime_dur5_pilot",
        log=log,
    )


# ------------------------------------------------------------------------------- confirmatory study
def load_protocol(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def build_event_bank(
    protocol: dict, count_sweep_dir: str | Path, simulator_root: str | Path, out: str | Path
) -> Path:
    """Builds the protocol's fresh event bank with the frozen campaign code and copies it to `out`."""
    env = prepare_simulator(count_sweep_dir, simulator_root)
    if not env.ok:
        raise RuntimeError("; ".join(env.failures))
    ev = protocol["events"]
    f = env.campaign.build_events(
        protocol["d"], ev["pool_seed"], ev["n_pool"], tuple(ev["alloc"]), tuple(ev["footprints"])
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(f, out)
    return out


def _shard_worker(args: tuple) -> dict:
    count_sweep_dir, simulator_root, events_file, items, protocol = args
    res = run_capped_arms(
        count_sweep_dir,
        simulator_root,
        events_file,
        items,
        arms=tuple(protocol["arms"]),
        duration=protocol["duration_cap"],
        shots=protocol["shots"],
        decoders=tuple(protocol["decoders"]),
        seed_base=protocol["seed_base"],
        study=protocol["name"],
        log=lambda *a: None,
    )
    return asdict(res)


def run_shard(
    protocol: dict,
    count_sweep_dir: str | Path,
    simulator_root: str | Path,
    events_file: str | Path,
    shard: int,
    *,
    workers: int = 2,
    log=print,
) -> dict:
    """Runs every arm and mode for events with index % shards == shard, split across worker processes."""
    import multiprocessing as mp  # noqa: PLC0415
    from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415

    with np.load(events_file) as z:
        n = int(z["stratum"].shape[0])
    items = [e for e in range(n) if e % protocol["shards"] == shard]
    parts = [items[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    args = [
        (str(count_sweep_dir), str(simulator_root), str(events_file), part, protocol)
        for part in parts
        if part
    ]
    with ProcessPoolExecutor(max_workers=len(args), mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_shard_worker, args))
    rows = [r for res in results for r in res["rows"]]
    failures = [f for res in results for f in res["failures"]]
    log(
        f"shard {shard}: {len(items)} events, {len(rows)} tasks, {time.perf_counter() - t0:.0f} s, failures {failures}"
    )
    return {
        "protocol": protocol["name"],
        "shard": shard,
        "items": items,
        "rows": rows,
        "failures": failures,
        "mask_hashes_ok": all(res["mask_hashes_ok"] for res in results),
        "environment": results[0]["environment"] if results else {},
        "seconds": time.perf_counter() - t0,
    }


def analyze(
    protocol: dict, shard_files: list[str | Path], events_file: str | Path, quiet_file: str | Path
) -> dict:
    """Merges shard results and applies the protocol's frozen analysis and decision rule."""
    from breakwater_qec.bootstrap import StratifiedEventBootstrap  # noqa: PLC0415
    from breakwater_qec.estimands import QuietBaseline  # noqa: PLC0415
    from breakwater_qec.events import EventBank  # noqa: PLC0415
    from breakwater_qec.records import TaskTable  # noqa: PLC0415

    bank = EventBank.from_npz(events_file)
    table = TaskTable._empty(bank.n)
    failures, shards_seen = [], set()
    for f in shard_files:
        s = json.loads(Path(f).read_text())
        shards_seen.add(s["shard"])
        failures += s["failures"]
        if not s["mask_hashes_ok"]:
            failures.append(f"shard {s['shard']}: mask hash check failed")
        for r in s["rows"]:
            for dec, hist in r["hist"].items():
                table._put((r["arm"], dec, r["mode"]), int(r["event"]), hist, r["shots"])
    missing = sorted(set(range(protocol["shards"])) - shards_seen)
    if missing:
        failures.append(f"shards missing: {missing}")
    a = protocol["analysis"]
    boot = StratifiedEventBootstrap(bank, n_boot=a["bootstrap"]["n_boot"], seed=a["bootstrap"]["seed"])
    baseline = QuietBaseline.from_pacer_json(quiet_file, protocol["d"], tuple(protocol["decoders"]))
    from breakwater_qec.protocol_analysis import compare, decide  # noqa: PLC0415

    out = compare(
        table,
        boot,
        baseline,
        [a["primary"]] + a["secondary"],
        within_event="binomial",
        baseline_draws=False,
        reference_key="typed_excess",
    )
    decision = decide(a["decision"], out[0])
    return {
        "protocol": protocol["name"],
        "n_events": bank.n,
        "events_sha256": bank.sha256,
        "tasks": sum(int((v > 0).sum()) for v in table.shots.values()),
        "failures": failures,
        "valid": not failures,
        "decision": decision,
        "comparisons": out,
    }


def report_markdown(result: dict) -> str:
    lines = [
        f"# {result['protocol']}: result",
        "",
        f"**Decision (frozen rule, primary comparison):** {result['decision']}",
        "",
        f"{result['n_events']} fresh events, {result['tasks']} decoder-task series; events file SHA-256 "
        f"`{result['events_sha256'][:16]}`. Valid: {result['valid']}.",
        "",
        "| comparison | decoder | comparator/typed ratio (95%) | difference (95%) | difference (Bonferroni, 4) |",
        "|---|---|---|---|---|",
    ]
    for c in result["comparisons"]:
        dec = (
            c["decoder"] + ("" if c["deployable"] else " (oracle)") + (" **primary**" if c["primary"] else "")
        )
        ratio = (
            "—"
            if c["ratio"] is None
            else f"{c['ratio']:.2f} ({c['ratio_ci95'][0]:.2f}-{c['ratio_ci95'][1]:.2f})"
        )
        lines.append(
            f"| {c['comparison']} | {dec} | {ratio} | {c['diff']:.2e} ({c['diff_ci95'][0]:.2e}, "
            f"{c['diff_ci95'][1]:.2e}) | ({c['diff_ci_bonferroni'][0]:.2e}, {c['diff_ci_bonferroni'][1]:.2e}) |"
        )
    if result["failures"]:
        lines += ["", "Failures: " + "; ".join(result["failures"])]
    return "\n".join(lines) + "\n"
