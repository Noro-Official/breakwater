"""Re-run published impacts through the released PACER simulator and test them against the published counts.

The simulator is not part of Breakwater: it is the pinned December 2026 release in the folder
``pacer_simulator/`` of Noro-Official/lattice-surgery-burst-protection (MIT licence). Breakwater finds a
checkout, checks that the simulator's pinned files match their freeze (the simulator does this itself),
runs ``reproduce_impact.py`` for one impact and compares the four counts (Z and X basis, standard and held
schedules) with the published ones.

Re-runs on another machine agree statistically, not bit for bit: readout tables are rebuilt on first use
and library versions differ (see the simulator's README). So the comparison is a test: for each count, the
re-run and published failures out of equal shots are compared with an exact conditional binomial test.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from breakwater_qec.hold.analysis import DISTANCES, data_bytes, load

ENV_VAR = "BREAKWATER_PACER_ARCHIVE"  # a checkout of lattice-surgery-burst-protection
SIMULATOR_DIR = "pacer_simulator"
CELLS = ("Z_base", "Z_hold50", "X_base", "X_hold50")


def find_simulator(path: str | Path | None = None) -> Path | None:
    """Locate ``pacer_simulator/``: an explicit path (the folder or the repository), then
    $BREAKWATER_PACER_ARCHIVE, then a sibling checkout of lattice-surgery-burst-protection."""
    candidates: list[Path] = []
    for c in (path, os.environ.get(ENV_VAR)):
        if c:
            c = Path(c)
            candidates += [c, c / SIMULATOR_DIR, *(p / SIMULATOR_DIR for p in c.parents[:3])]
    candidates += _sibling_candidates()
    for c in candidates:
        if (c / "reproduce_impact.py").is_file() and (c / "pinned_env.py").is_file():
            return c.resolve()
    return None


def stage_inputs(simulator: Path, distance: int) -> list[str]:
    """Put the published selection and counts where ``reproduce_impact.py`` reads them, from Breakwater's
    checked copies. Existing files are left alone if identical and refused if they differ."""
    res = simulator / "experiments" / "pacer_timing" / "results"
    res.mkdir(parents=True, exist_ok=True)
    staged = []
    for name in ("p4_mb_selection.json", f"p4_mb_d{distance}.json"):
        raw = data_bytes(name)
        dest = res / name
        if dest.exists():
            if dest.read_bytes() != raw:
                raise RuntimeError(f"{dest} exists and differs from the published file; move it away first")
            continue
        dest.write_bytes(raw)
        staged.append(str(dest))
    return staged


@dataclass
class CellTest:
    cell: str
    published: int
    rerun: int
    p_value: float


def _sibling_candidates() -> list[Path]:
    """A lattice-surgery-burst-protection checkout beside this source tree or in the working directory."""
    here = Path(__file__).resolve()
    out = [p / "lattice-surgery-burst-protection" / SIMULATOR_DIR for p in here.parents[3:6]]
    return out + [Path.cwd() / "lattice-surgery-burst-protection" / SIMULATOR_DIR]


@dataclass
class RerunResult:
    distance: int
    impact: int
    event_index: int
    cells: list[CellTest]
    pinned_files_ok: bool
    pool_hash_ok: bool
    dose_ok: bool
    alpha: float
    log: str

    @property
    def p_min(self) -> float:
        return min(c.p_value for c in self.cells)

    @property
    def passed(self) -> bool:
        """Consistent at level alpha after a Bonferroni correction over the four counts, with the pinned files
        matching their freeze and the regenerated impacts matching the selection's median peak dose.

        The impact pool's byte hash is reported but not required: it depends on the floating-point library of
        the machine that regenerates it (the simulator's README records the same mismatch on Linux)."""
        return self.pinned_files_ok and self.dose_ok and self.p_min * len(self.cells) >= self.alpha

    def report(self) -> str:
        lines = [
            f"d = {self.distance}, impact {self.impact} (event {self.event_index})",
            f"pinned simulator files match the freeze: {self.pinned_files_ok}",
            f"regenerated impacts match the selection's median peak dose: {self.dose_ok}",
            f"impact pool byte hash matches (machine-dependent, informational): {self.pool_hash_ok}",
            "| count | published | re-run | p (exact, equal shots) |",
            "|---|---|---|---|",
        ]
        for c in self.cells:
            lines.append(f"| {c.cell} | {c.published} | {c.rerun} | {c.p_value:.3g} |")
        lines.append(
            ("CONSISTENT" if self.passed else "NOT CONSISTENT")
            + f" with the published counts (Bonferroni over {len(self.cells)} counts, alpha = {self.alpha:g})"
        )
        return "\n".join(lines)


def compare(published: dict, rerun: dict) -> list[CellTest]:
    """Exact test that two failure counts from equal shots share one rate: k1 ~ Binomial(k1 + k2, 1/2)."""
    out = []
    for c in CELLS:
        a, b = int(published[c]), int(rerun[c])
        from scipy.stats import binomtest  # slow to import, and only needed here

        p = 1.0 if a + b == 0 else float(binomtest(a, a + b, 0.5).pvalue)
        out.append(CellTest(c, a, b, p))
    return out


def parse_output(text: str) -> tuple[dict, bool, bool, bool]:
    """The JSON block and the check lines printed by ``reproduce_impact.py``: pinned files, pool hash, and
    the median log10 peak dose of the chosen impacts against the selection's (equal to 1e-9)."""
    lines = text.splitlines()
    pinned = any(ln.startswith("pinned files match the freeze:") and "False" not in ln for ln in lines)
    pool = any(ln.startswith("impact pool hash matches the selection: True") for ln in lines)
    dose = False
    for ln in lines:
        if ln.startswith("median log10 peak dose:") and "selection:" in ln:
            a, b = ln.split(":", 1)[1].split("selection:")
            x, y = float(a), float(b)
            dose = abs(x - y) <= 1e-9 * max(abs(y), 1.0)
    start = text.index('{\n "rerun"')
    return json.loads(text[start:]), pinned, pool, dose


def rerun(
    distance: int,
    impact: int,
    simulator: str | Path | None = None,
    alpha: float = 0.01,
    python: str | None = None,
    timeout: float | None = None,
) -> RerunResult:
    """Re-run one published impact of study MB through the released simulator (needs stim and pymatching;
    about ten minutes at d = 9 the first time, while circuits are built and cached)."""
    if distance not in DISTANCES:
        raise ValueError(f"distance must be one of {DISTANCES}")
    n = len(load(f"p4_mb_d{distance}.json")["event_records"])
    if not 0 <= impact < n:
        raise ValueError(f"impact must be in 0..{n - 1}")
    sim = find_simulator(simulator)
    if sim is None:
        raise FileNotFoundError(
            "PACER simulator not found. Clone https://github.com/Noro-Official/lattice-surgery-burst-protection "
            f"and pass its path, or set ${ENV_VAR} to it."
        )
    for mod in ("stim", "pymatching"):
        if _missing(mod, python):
            raise ModuleNotFoundError(f"the simulator needs {mod}: pip install 'breakwater-qec[open]'")
    stage_inputs(sim, distance)
    proc = subprocess.run(
        [python or sys.executable, "reproduce_impact.py", str(distance), str(impact)],
        cwd=sim,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"reproduce_impact.py failed ({proc.returncode}):\n{proc.stderr[-4000:]}")
    block, pinned, pool, dose = parse_output(proc.stdout)
    cells = compare(block["published"], block["rerun"])
    return RerunResult(
        distance, impact, int(block["rerun"]["event_index"]), cells, pinned, pool, dose, alpha, proc.stdout
    )


def _missing(module: str, python: str | None) -> bool:
    r = subprocess.run([python or sys.executable, "-c", f"import {module}"], capture_output=True)
    return r.returncode != 0
