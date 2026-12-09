"""Gate for making the repository public: secrets, machine paths and what needs the private simulator.

    python scripts/check_public.py            # exit 1 if anything blocks publication

Blocks: anything that looks like a credential, a private key, the PACER VM key file, or an absolute path on a
developer machine in a tracked file. Reports, without blocking: files that name PACER's private repositories
and modules that import code needing PACER's simulator (they stay usable only with that simulator, which is
fine to publish as long as it is said).
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = {
    "credential": re.compile(
        r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gho_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
        r"|xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,}"
    ),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "VM key file": re.compile(r"pacer_m1_vm\.key"),
    "machine path": re.compile(r"/home/claude/|/sessions/rcw-|C:\\\\Users\\\\admin|/Users/[a-z]+/"),
}
ALLOW_MACHINE_PATH = {"scripts/check_public.py", "research/experiments/local/RUN_ME.txt"}
PRIVATE_NAMES = re.compile(r"pacer-research|waveguide-please|lattice-surgery-burst-protection")
NEEDS_SIMULATOR = ("regenerate", "chain_campaign", "campaigns", "archive", "golden")


def _excluded() -> list[str]:
    """Globs from scripts/public_exclude.txt: paths export_public.py leaves out of the public snapshot."""
    path = ROOT / "scripts" / "public_exclude.txt"
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def tracked() -> list[str]:
    """Tracked files that would be published: in the private repository, the export's exclusions are skipped."""
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    pats = _excluded()
    return [
        f
        for f in out.splitlines()
        if f and not any(fnmatch.fnmatch(f, p) or (p.endswith("/**") and f.startswith(p[:-2])) for p in pats)
    ]


def main() -> int:
    blocks, named = [], []
    for f in tracked():
        p = ROOT / f
        try:
            text = p.read_text(errors="strict")
        except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
            continue
        for kind, rx in BLOCK.items():
            if kind == "machine path" and f in ALLOW_MACHINE_PATH:
                continue
            if kind == "VM key file" and f == "scripts/check_public.py":
                continue
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                blocks.append(f"{f}:{line}: {kind}")
        if PRIVATE_NAMES.search(text) and f != "scripts/check_public.py":
            named.append(f)
    sim = sorted(
        f
        for f in tracked()
        if f.startswith("src/")
        and f.endswith(".py")
        and any(f"breakwater_qec/{m}.py" in f for m in NEEDS_SIMULATOR)
    )
    print(f"{len(tracked())} tracked files")
    print(f"blocking: {len(blocks)}")
    for b in blocks:
        print("  " + b)
    print(
        f"name PACER's private repositories (fine to publish; they say where the private simulator lives): {len(named)}"
    )
    for n in named:
        print("  " + n)
    print("modules that need PACER's simulator to run (publishable; document as optional):")
    for s in sim:
        print("  " + s)
    return 1 if blocks else 0


if __name__ == "__main__":
    raise SystemExit(main())
