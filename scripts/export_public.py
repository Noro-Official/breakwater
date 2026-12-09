"""Make a clean public snapshot of Breakwater: tracked files only, minus scripts/public_exclude.txt, no history.

    python scripts/export_public.py OUT_DIR [--ref HEAD]

The private repository's history contains unpublished research and developer-machine paths, so the public
repository starts from a snapshot rather than by changing this repository's visibility. The script copies
the tracked files at REF, drops the excluded paths, runs scripts/check_public.py inside the snapshot, and
makes one initial commit there. It never pushes; pushing to the new public repository is the owner's step
(see docs/RELEASING.md).
"""

from __future__ import annotations

import argparse
import fnmatch
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def excluded_patterns() -> list[str]:
    lines = (ROOT / "scripts" / "public_exclude.txt").read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def is_excluded(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) or (p.endswith("/**") and path.startswith(p[:-2])) for p in patterns)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--ref", default="HEAD")
    args = ap.parse_args()
    out: Path = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)

    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", args.ref],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    patterns = excluded_patterns()
    kept = [f for f in files if not is_excluded(f, patterns)]
    for f in kept:
        blob = subprocess.run(
            ["git", "show", f"{args.ref}:{f}"], cwd=ROOT, check=True, capture_output=True
        ).stdout
        dest = out / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
    print(f"copied {len(kept)} of {len(files)} tracked files; left out {len(files) - len(kept)}")

    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=out, check=True)
    subprocess.run(["git", "add", "-A"], cwd=out, check=True)
    gate = subprocess.run([sys.executable, "scripts/check_public.py"], cwd=out)
    if gate.returncode != 0:
        print("check_public.py blocks this snapshot; fix the source or the exclude list. Nothing committed.")
        return 1
    rev = subprocess.run(
        ["git", "rev-parse", "--short", args.ref], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(
        ["git", "commit", "-q", "-m", f"Breakwater public release (snapshot of private {rev})"],
        cwd=out,
        check=True,
    )
    print(f"snapshot committed in {out}; review it, then push it to the new public repository")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
