"""Regeneration tests: rerun archived tasks through PACER's native simulator and compare statistically.

Stored-data checks (`golden.py`) verify the analysis layer. This module checks the simulation chain: it
reruns a fixed, outcome-blind sample of the protection-count sweep (6 November 2026) through the frozen
`p1core.py` and the PACER simulator modules, and compares the new per-task failure counts with the archive.

Exact agreement is not expected. Stim's seeded sampling differs across machines and versions; PACER's own
control rerun of 6 November (CONTROL_REPRODUCTION.json) did not reproduce histograms bit for bit. So the
comparison is statistical. For each task, new and archived failure counts are two independent binomial
samples with the same shots, and under the null hypothesis the same failure probability:

* pooled test: given the total M = sum(k_new + k_old), sum(k_new) ~ Binomial(M, 1/2) (exact, two-sided);
* dispersion test: sum over tasks of (k_new - k_old)^2 / (k_new + k_old) ~ chi-square, one degree of
  freedom per task with any failure, which catches per-event disagreements that cancel in the pool.

The run passes when the frozen sources match their recorded hashes, every layout mask reproduces its
recorded hash, and both tests have p > alpha (default 0.001).

Requires: stim, pymatching, scipy and the PACER simulator source (`scripts/`, `src/`, `configs/` of the
research repository) on disk. None of these are Breakwater dependencies; this module imports them lazily.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Frozen sources of the count sweep, as published in the reproducibility package.
FROZEN_SHA256 = {
    "p1core.py": "74474cb2050e76463bdee47135cbbca25c0c7637c96fda32875b9e426713be87",
    "campaign.py": "19ee208e5431b1f21c1a5b6376b26830fe08373d244aa0b552dbf416a42d31cd",
    "config.json": "6ae3cdc46d8b56b43d35783f2e4772d25bf0ebffb938eafdeadb12bb5f4ec176",
}
# Simulator commit the regeneration workflow pins (waveguide-please, branch publication-cleanup).
SIMULATOR_COMMIT = "e50dc7a133b8c37fcfe0a610496b0ebb63320472"
# Inputs the simulator reads from its own tree. The calibration report is not on the pinned branch; the
# workflow takes it from branch p1-calibration-extension (6b18981), where two copies are byte-identical.
SIMULATOR_INPUT_SHA256 = {
    "configs/pacer/pacer_bridge_v1.yaml": "c5c3332699224269af9bd2c9a5d04728389dc7e61eef2aa9672edad5f9ee3aa6",
    "data/reports/pacer_bridge_v1_calibration_20260918/PACER_BRIDGE_V1_CALIBRATION.json": "6d1d8b46bce18047ac2f52a948a20f8ea8cf424ddb625bcf4a11f1173302dfd3",
}
DEFAULT_CONDITIONS = ("n117|typed", "n168|shallow")
DEFAULT_EVENTS_FROM_STRATUM = 0
DEFAULT_N_EVENTS = 8
# Readout lookup tables frozen by the d = 13 decoder-validity study; rebuilding them adds Monte Carlo noise.
FROZEN_TABLES_DIR = (
    Path(__file__).resolve().parents[2] / "research" / "regeneration" / "frozen_readout_tables"
)


# ------------------------------------------------------------------------------------------- statistics
def binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p-value of k successes in n trials at success probability 1/2."""
    if n == 0:
        return 1.0
    lp = [
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
        for i in range(n + 1)
    ]
    cutoff = lp[k] + 1e-9
    return min(1.0, sum(math.exp(v) for v in lp if v <= cutoff))


def chi2_sf(x: float, df: int) -> float:
    """Upper tail of the chi-square distribution: Q(df/2, x/2), the regularized upper incomplete gamma."""
    if df <= 0:
        return 1.0
    a, z = df / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    if z < a + 1:  # series for the lower function P, then Q = 1 - P
        term = total = 1.0 / a
        ap = a
        for _ in range(10000):
            ap += 1
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)  # Lentz continued fraction for Q
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(-z + a * math.log(z) - math.lgamma(a)) * h)


@dataclass
class TaskComparison:
    condition: str
    event: int
    mode: str
    shots: int
    archived_failures: int
    new_failures: int
    identical_histogram: bool


@dataclass
class RegenerationReport:
    passed: bool
    alpha: float
    tasks: list[TaskComparison]
    pooled_new: int
    pooled_archived: int
    pooled_p: float
    dispersion_chi2: float
    dispersion_df: int
    dispersion_p: float
    identical_fraction: float
    source_hashes_ok: bool
    mask_hashes_ok: bool
    failures: list[str] = field(default_factory=list)
    environment: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)


def compare(tasks: list[TaskComparison], alpha: float) -> dict:
    """Pooled exact binomial test and per-task dispersion test (see module docstring)."""
    k_new = sum(t.new_failures for t in tasks)
    k_old = sum(t.archived_failures for t in tasks)
    chi2, df = 0.0, 0
    for t in tasks:
        m = t.new_failures + t.archived_failures
        if m > 0:
            chi2 += (t.new_failures - t.archived_failures) ** 2 / m
            df += 1
    pooled_p = binomial_two_sided_p(k_new, k_new + k_old)
    dispersion_p = chi2_sf(chi2, df)
    return {
        "pooled_new": k_new,
        "pooled_archived": k_old,
        "pooled_p": pooled_p,
        "dispersion_chi2": chi2,
        "dispersion_df": df,
        "dispersion_p": dispersion_p,
        "statistics_pass": pooled_p > alpha and dispersion_p > alpha,
    }


# ------------------------------------------------------------------------------------------- simulation
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _archived_rows(path: Path) -> dict[tuple[str, int, str], dict]:
    with gzip.open(path, "rt") as f:
        return {(r["condition"], int(r["event_index"]), r["input_mode"]): r for r in csv.DictReader(f)}


def install_frozen_tables(cache: Path, tables_dir: Path = FROZEN_TABLES_DIR) -> bool:
    """Copies the frozen readout tables into p1core's cache after checking their recorded SHA-256."""
    sums = {}
    for line in (tables_dir / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().lstrip("*")] = digest
    cache.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, digest in sums.items():
        if _sha(tables_dir / name) != digest:
            ok = False
        shutil.copy2(tables_dir / name, cache / name)
    return ok


@dataclass
class SimulatorEnv:
    """The frozen PACER core loaded against a simulator checkout, in a fresh working folder."""

    work: Path
    p1core: Any
    campaign: Any
    ok: bool
    failures: list[str]


def prepare_simulator(count_sweep_dir: str | Path, simulator_root: str | Path) -> SimulatorEnv:
    """Copies the frozen p1core/campaign/config into a fresh folder, checks every hash, installs the frozen
    readout tables, and imports the core against `simulator_root`. Modules are imported only if all checks pass."""
    count_sweep_dir, simulator_root = Path(count_sweep_dir).resolve(), Path(simulator_root).resolve()
    failures: list[str] = []
    work = Path(tempfile.mkdtemp(prefix="breakwater-sim-"))
    sources = {
        "p1core.py": count_sweep_dir / "analysis_source" / "p1core.py",
        "campaign.py": count_sweep_dir / "analysis_source" / "campaign.py",
        "config.json": count_sweep_dir / "config.json",
    }
    for name, src in sources.items():
        if _sha(src) != FROZEN_SHA256[name]:
            failures.append(f"{name}: SHA-256 differs from the frozen source")
        shutil.copy2(src, work / name)
    for rel, digest in SIMULATOR_INPUT_SHA256.items():
        path = simulator_root / rel
        if not path.is_file():
            failures.append(f"simulator input missing: {rel}")
        elif _sha(path) != digest:
            failures.append(f"simulator input {rel}: SHA-256 differs from the recorded input")
    if not failures and not install_frozen_tables(work / "cache"):
        failures.append("frozen readout tables: SHA-256 mismatch")
    if failures:
        return SimulatorEnv(work, None, None, False, failures)
    sys.path[:0] = [str(work), str(simulator_root)]
    import campaign  # noqa: PLC0415
    import p1core  # noqa: PLC0415  (frozen PACER core, copied above)

    return SimulatorEnv(work, p1core, campaign, True, [])


def run(
    count_sweep_dir: str | Path,
    simulator_root: str | Path,
    *,
    conditions=DEFAULT_CONDITIONS,
    stratum: int = DEFAULT_EVENTS_FROM_STRATUM,
    n_events: int = DEFAULT_N_EVENTS,
    alpha: float = 0.001,
    log=print,
) -> RegenerationReport:
    """Reruns a sample of count-sweep tasks and compares them with the archive.

    The sample is fixed before any outcome is seen: the first `n_events` events of `stratum` in bank order,
    every listed condition, both input modes, with the archived trajectory seeds.

    Args:
        count_sweep_dir: `data/count_sweep` of the reproducibility repository.
        simulator_root: A checkout of the PACER research repository (holding `scripts/`, `src/`, `configs/`).
    """
    t0 = time.perf_counter()
    count_sweep_dir, simulator_root = Path(count_sweep_dir).resolve(), Path(simulator_root).resolve()
    failures: list[str] = []
    study = json.loads((count_sweep_dir / "study.json").read_text())
    frozen = json.loads((count_sweep_dir / "FROZEN_PROTOCOL.json").read_text())

    env = prepare_simulator(count_sweep_dir, simulator_root)
    failures += env.failures
    source_ok = env.ok
    if not source_ok:
        return RegenerationReport(
            passed=False,
            alpha=alpha,
            tasks=[],
            pooled_new=0,
            pooled_archived=0,
            pooled_p=float("nan"),
            dispersion_chi2=float("nan"),
            dispersion_df=0,
            dispersion_p=float("nan"),
            identical_fraction=0.0,
            source_hashes_ok=False,
            mask_hashes_ok=False,
            failures=failures,
            seconds=time.perf_counter() - t0,
        )
    work, p, cp = env.work, env.p1core, env.campaign
    events_file = work / study["events_file"]
    shutil.copy2(count_sweep_dir / study["events_file"], events_file)
    import numpy as np  # noqa: PLC0415

    # Rebuild the layout masks exactly as extend_counts.prepare() did, then check their recorded hashes.
    eligible = int(p.eligible(9).sum())
    masks = {}
    for name in conditions:
        if name.endswith("|typed"):
            n = int(name[1:].split("|")[0])
            masks[name] = np.nonzero(p.mask_typed(9, (eligible - n) / eligible, 5))[0].tolist()
        elif name == "n168|shallow":
            masks[name] = np.nonzero(p.mask_blind(9, 0.3, int(round(6 * 9 / 13))))[0].tolist()
        else:
            raise ValueError(f"no mask recipe for condition {name!r}")
    mask_ok = True
    for name, mask in masks.items():
        got = p.mask_hash(cp._mk(9, mask))
        if got != frozen["mask_hashes"][name]:
            failures.append(f"{name}: mask hash {got} differs from recorded {frozen['mask_hashes'][name]}")
            mask_ok = False

    with np.load(events_file) as z:
        stratum_of = z["stratum"]
    items = [int(e) for e in np.nonzero(stratum_of == stratum)[0][:n_events]]
    archived = _archived_rows(count_sweep_dir / "per_event_counts.csv.gz")
    log(f"sample: conditions {list(conditions)}, events {items} (stratum {stratum}), modes Z and X")

    tasks: list[TaskComparison] = []
    for name, mask in masks.items():
        group = {"mask": mask, "tm": 9, "footprint": 1.0, "gap": p.STRONG_GAP_HZ}
        for mode in ("Z", "X"):
            tb = time.perf_counter()
            args = (
                study["name"],
                str(events_file),
                9,
                mode,
                group,
                [{"name": name, "mask_name": name, "tm": 9}],
                items,
                int(study["shots"]),
                ("D0C",),
                int(study["seed"]),
            )
            out = cp.block(args)
            for row in out["rows"]:
                hist = row["hist"]["D0C"]
                old = archived[(name, row["e"], mode)]
                old_hist = [
                    int(old[c]) for c in ("histogram_00", "histogram_01", "histogram_10", "histogram_11")
                ]
                tasks.append(
                    TaskComparison(
                        name,
                        row["e"],
                        mode,
                        row["shots"],
                        int(old["any_output_failures"]),
                        row["shots"] - hist[0],
                        hist == old_hist,
                    )
                )
            log(f"  {name} {mode}: {len(out['rows'])} tasks in {time.perf_counter() - tb:.0f} s")

    stats = compare(tasks, alpha)
    import pymatching  # noqa: PLC0415
    import stim  # noqa: PLC0415

    environment = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "stim": stim.__version__,
        "pymatching": pymatching.__version__,
        "simulator_root": str(simulator_root),
        "archived_runtime": frozen.get("runtime"),
    }
    if not stats["statistics_pass"]:
        failures.append(f"statistical comparison failed at alpha {alpha}")
    return RegenerationReport(
        passed=source_ok and mask_ok and stats["statistics_pass"],
        alpha=alpha,
        tasks=tasks,
        pooled_new=stats["pooled_new"],
        pooled_archived=stats["pooled_archived"],
        pooled_p=stats["pooled_p"],
        dispersion_chi2=stats["dispersion_chi2"],
        dispersion_df=stats["dispersion_df"],
        dispersion_p=stats["dispersion_p"],
        identical_fraction=sum(t.identical_histogram for t in tasks) / max(1, len(tasks)),
        source_hashes_ok=source_ok,
        mask_hashes_ok=mask_ok,
        failures=failures,
        environment=environment,
        seconds=time.perf_counter() - t0,
    )
