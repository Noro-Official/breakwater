"""Run what CI runs, on any machine (Linux, macOS, Windows), and say which steps pass.

    python scripts/ci.py                          # checks, tests, wheel build, fresh install, quickstart
    python scripts/ci.py --archive PATH           # also the PACER-archive freshness checks (as ci.yml)
    python scripts/ci.py --skip-tests             # everything but pytest
    python scripts/ci.py --system-site-packages   # fresh venv reuses installed numpy/scipy/stim (offline)

Mirrors .github/workflows/ci.yml: the type check, the private-content check, pytest, the freshness checks
(with --archive), and the fresh-install job (a clean virtual environment, a non-editable install of the
built wheel, commands run from outside the source tree). Exit status is 0 only if every step passed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, cmd, results, cwd=ROOT, env=None, optional=False):
    t = time.time()
    print(f"\n=== {name}\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    try:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env)
        ok = r.returncode == 0
    except FileNotFoundError as e:
        ok, r = False, None
        print(e)
    status = "pass" if ok else ("skip" if optional else "FAIL")
    results.append((name, status, time.time() - t))
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--archive", help="the PACER archive (lattice-surgery-burst-protection) for freshness checks"
    )
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument(
        "--system-site-packages",
        action="store_true",
        help="let the fresh venv see this Python's packages (no downloads needed)",
    )
    ap.add_argument("--keep", action="store_true", help="keep the temporary venv and build folder")
    a = ap.parse_args()
    py = sys.executable
    results: list = []
    env = dict(os.environ)
    if a.archive:
        env["BREAKWATER_PACER_ARCHIVE"] = str(Path(a.archive).resolve())
    if shutil.which("mypy") or _has("mypy"):
        run(
            "type check",
            [
                py,
                "-m",
                "mypy",
                "src/breakwater_qec",
                "packages/breakwater-pacer/src/breakwater_pacer",
                "--ignore-missing-imports",
            ],
            results,
        )
    else:
        results.append(("type check", "skip (mypy not installed)", 0.0))
    run("nothing private in tracked files", [py, "scripts/check_public.py"], results)
    run("API reference is up to date", [py, "scripts/api_docs.py", "--check"], results)
    if not a.skip_tests:
        run("tests", [py, "-m", "pytest", "-q"], results, env=env)
    if a.archive:
        tmp = Path(tempfile.mkdtemp())
        run(
            "robustness map is up to date",
            [py, "-m", "breakwater_qec.cli", "robustness", "--out", tmp / "rmap"],
            results,
            env=env,
        )
        run(
            "  (compare)",
            [
                py,
                "scripts/check_fresh.py",
                "docs/results/robustness_map.md",
                tmp / "rmap" / "robustness_map.md",
            ],
            results,
        )
        run(
            "decision report is up to date",
            [py, "-m", "breakwater_qec.cli", "report", "--out", tmp / "dr.md"],
            results,
            env=env,
        )
        run(
            "  (compare)",
            [py, "scripts/check_fresh.py", "docs/results/decision_report.md", tmp / "dr.md"],
            results,
        )
    work = Path(tempfile.mkdtemp(prefix="bw_ci_"))
    dist = work / "dist"
    built = run(
        "build the wheel",
        [py, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", dist, "."],
        results,
    )
    if built:
        venv = work / "venv"
        flags = ["--system-site-packages"] if a.system_site_packages else []
        if run("fresh virtual environment", [py, "-m", "venv", *flags, venv], results):
            vpy = (
                venv
                / ("Scripts" if os.name == "nt" else "bin")
                / ("python.exe" if os.name == "nt" else "python")
            )
            wheel = sorted(dist.glob("breakwater_qec-*.whl"))[-1]
            install = (
                [vpy, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", wheel]
                if a.system_site_packages
                else [vpy, "-m", "pip", "install", "-q", wheel]
            )
            if run("install the wheel (non-editable)", install, results):
                user = work / "user"
                user.mkdir()
                clean = {k: v for k, v in env.items() if k != "PYTHONPATH"}
                run(
                    "import from outside the source tree",
                    [
                        vpy,
                        "-c",
                        "import breakwater_qec as bw, pathlib; p = pathlib.Path(bw.__file__); "
                        "assert 'site-packages' in str(p), p; print(bw.__version__, p)",
                    ],
                    results,
                    cwd=user,
                    env=clean,
                )
                run("quickstart", [vpy, ROOT / "examples" / "00_quickstart.py"], results, cwd=user, env=clean)
                (user / "e.json").write_text(
                    '{"task": "exposure", "device": {"surface_code": 3}, '
                    '"options": {"radius_mm": [2.0, 4.0]}}'
                )
                run(
                    "experiment file round trip",
                    [vpy, "-m", "breakwater_qec.cli", "run", "e.json", "--out", "b"],
                    results,
                    cwd=user,
                    env=clean,
                )
                run(
                    "  (check the bundle)",
                    [vpy, "-m", "breakwater_qec.cli", "check", "b", "--recompute"],
                    results,
                    cwd=user,
                    env=clean,
                )
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print(f"\nkept {work}")
    print("\n" + "\n".join(f"{s:>28}  {n}  ({t:.0f} s)" for n, s, t in results))
    failed = [n for n, s, _ in results if s == "FAIL"]
    print(f"\n{'all steps passed' if not failed else f'{len(failed)} failed: ' + ', '.join(failed)}")
    return 1 if failed else 0


def _has(mod: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(mod) is not None


if __name__ == "__main__":
    sys.exit(main())
