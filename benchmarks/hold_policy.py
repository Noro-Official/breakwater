"""Does "pause, confirm, then hold or merge again" beat the published count trigger on simulated bursts?

    python benchmarks/hold_policy.py run -d 9 --basis Z --out runs/     # one preparation, all scenarios
    python benchmarks/hold_policy.py report runs/ --out docs/results/hold_policy.md

Set before the first run (24 December 2026):

- Primary question: at d = 9, for "strong" bursts, what share of the fixed 50-round hold's benefit does
  "evidence, pause, hold" keep at a false-delay rate of 1% of burst-free gates? Success: a point value of at least
  50%, and fewer failures than "count, hold" at the same 1% rate with a paired 95% interval that excludes no
  difference.
- Everything else is secondary: a 0.1% rate, the second merge, an outside alert, weak bursts, strong phase
  errors, bursts that recover faster than the evidence assumes, and distances 11 and 13.

Pilot (64 impacts, d = 9): the evidence first watched only the ZZ seam, and the impacts it missed sat on the XX seam,
so the bank was extended to both. Everything reported comes from the runs after that change, on impacts drawn with a
new seed. The question and the success rule above did not change.

The burst bank used for the evidence assumes a 30-round decay and never sees a study impact.
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from breakwater_qec.hold import policy as P

SEED = 2026122511
SCENARIOS = {
    "strong": P.Population(seed=SEED),
    "weak": P.Population(size=0.73, seed=SEED),  # PACER's weaker amplitude convention
    "phase": P.Population(phase=0.13, seed=SEED),  # phase errors of a circuit without echoes
    "fast": P.Population(tau=10.0, seed=SEED),  # recovers three times faster than the bank assumes
    "wide": P.Population(length_mm=2.8, seed=SEED),  # twice the footprint the bank assumes
}


def run(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    plan = P.Plan(args.distance, pause=args.pause)
    setups = {args.basis: P.Setup(plan, args.basis, quiet_shots=args.quiet)}
    print(f"setup {time.time() - t:.0f} s", flush=True)
    for name in args.scenarios.split(","):
        t = time.time()
        r = P.study(plan, SCENARIOS[name], impacts=args.impacts, shots=args.shots, setups=setups)
        (out / f"d{args.distance}_{name}_pause{args.pause}_{args.basis}.json").write_text(
            json.dumps(r) + "\n"
        )
        print(f"{name} {time.time() - t:.0f} s", flush=True)


SHOW = (
    "never",
    "always hold",
    "always merge again",
    "count, hold @0.01",
    "evidence, hold @0.01",
    "evidence, pause, hold @0.01",
    "evidence, pause, merge again @0.01",
    "alert, evidence, pause, hold @0.01",
    "count, hold @0.001",
    "evidence, pause, hold @0.001",
)
NAMES = {
    "strong": "Strong bursts",
    "weak": "Weak bursts (a third of the size)",
    "phase": "Strong bursts with 13% phase error",
    "fast": "Bursts that recover in 10 rounds, not the 30 the evidence assumes",
    "wide": "Bursts twice as wide as the evidence assumes",
}


def read(path: Path) -> dict:
    return json.loads(gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text())


def joined(folder: Path, stem: str) -> dict | None:
    """Both preparations of one run, from two raw files or from the packed one."""
    packed = folder / f"{stem}.json.gz"
    if packed.exists():
        return read(packed)
    if not all((folder / f"{stem}_{b}.json").exists() for b in "ZX"):
        return None
    z, x = (read(folder / f"{stem}_{b}.json") for b in "ZX")
    for p, q in zip(z["impacts"], x["impacts"], strict=True):
        if (p["x_mm"], p["y_mm"], p["onset"]) != (q["x_mm"], q["y_mm"], q["onset"]):
            raise ValueError(f"{stem}: the two preparations used different impacts")
        p["X"] = q["X"]
    z["quiet"]["X"] = x["quiet"]["X"]
    return z


def section(r: dict, title: str) -> list[str]:
    keep = [line for line in P.table(r).splitlines() if line.split(" | ")[0].strip("| ") in SHOW]
    keep.sort(key=lambda line: SHOW.index(line.split(" | ")[0].strip("| ")))
    head = P.table(r).splitlines()[:2]
    n = len(r["impacts"])
    out = [
        f"### {title}",
        "",
        f"{n} impacts, {r['shots']} shots per impact and preparation.",
        "",
        *head,
        *keep,
        "",
    ]
    for rate in ("0.01", "0.001"):
        d, (lo, hi) = P.difference(r, f"evidence, pause, hold @{rate}", f"count, hold @{rate}")
        out.append(
            f"Evidence with a pause minus the count trigger, both at a false-delay rate of {float(rate):.1%}: "
            f"{d:+d} failures [{lo:+.0f}, {hi:+.0f}]."
        )
    return [*out, ""]


def pacer(folder: Path) -> list[str]:
    a = [read(folder / f"pacer_d9_{b}.json")["impacts"] for b in "ZX"]
    v = {k: np.array([x[k] + y[k] for x, y in zip(*a, strict=True)], float) for k in a[0][0] if k != "onset"}
    n = len(a[0])
    draws = np.random.default_rng(0).integers(0, n, (20000, n))
    std, held = v["standard"], v["held"]
    out = ["| trigger | false holds | failures | hold benefit kept |", "|---|---:|---:|---:|"]
    out += [f"| never hold | | {std.sum():.0f} | |", f"| always hold | | {held.sum():.0f} | |"]
    for stat in ("count", "evidence"):
        for rate in ("0.01", "0.001"):
            f = v[f"{stat} @{rate}"]
            kept = (std - f)[draws].sum(1) / (std - held)[draws].sum(1)
            lo, hi = np.percentile(kept, [2.5, 97.5])
            point = (std - f).sum() / (std - held).sum()
            out.append(f"| {stat} | {float(rate):.1%} | {f.sum():.0f} | {point:.0%} [{lo:.0%}, {hi:.0%}] |")
    return out


def report(args: argparse.Namespace) -> None:
    folder, out = Path(args.runs), Path(args.out)
    note = json.loads((folder / "note.json").read_text())
    text = [
        "# Pause, confirm, then hold or merge again",
        "",
        "Generated by `python benchmarks/hold_policy.py report`; the raw counts are in `hold_policy/`.",
        "",
        "All numbers are simulated. Intervals are 95%, from resampling impacts.",
        "",
        *note["summary"],
        "",
        "## On PACER's own simulator (d = 9)",
        "",
        "128 test impacts, 256 shots per impact and preparation. The evidence learned its bursts from other impacts.",
        "The released simulator has no pause, so each trigger decides once.",
        "",
        *pacer(folder),
        "",
        "## On Breakwater's open model",
        "",
        "Rates are the share of burst-free gates that a policy delays in full. The pause is 4 rounds and 5% of",
        "burst-free gates take it. The delay is 50 rounds. Start rounds are random up to the end of the ZZ merge.",
        "",
    ]
    for d in (9, 11):
        for name in SCENARIOS:
            r = joined(folder, f"d{d}_{name}_pause4")
            if r is None:
                continue
            with gzip.GzipFile(folder / f"d{d}_{name}_pause4.json.gz", "wb", mtime=0) as f:
                f.write((json.dumps(r) + "\n").encode())
            text += section(r, f"{NAMES[name]}, d = {d}")
    text += [
        "## Two merges, one decoder (d = 9)",
        "",
        "Failures on the same shots when the matcher trusts the second merge alone, and when it also has the detector",
        "that compares the two merges. Z preparation, impacts of at least 5 keV.",
        "",
        "| rounds added | rounds of the second merge | second merge alone | both merges | ratio |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in json.loads((folder / "link.json").read_text())["rows"]:
        lo, hi = r["ratio_95"]
        text.append(
            f"| {r['added']} | {r['merge_again']} | {r['alone']} | {r['linked']} | "
            f"{r['linked'] / r['alone']:.2f} [{lo:.2f}, {hi:.2f}] |"
        )
    from breakwater_qec.hold import recover  # noqa: PLC0415

    rows = [
        recover.Erasure(**{k: v for k, v in x.items() if k != "rate"})
        for x in json.loads((folder / "recover.json").read_text())
    ]
    text += [
        "",
        "## Erase the parity, then try to get it back (d = 9)",
        "",
        recover.table(rows),
        "",
        *note["after"],
        "",
    ]
    out.write_text("\n".join(text))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("-d", "--distance", type=int, default=9)
    r.add_argument("--basis", choices=["Z", "X"], required=True)
    r.add_argument("--pause", type=int, default=4)
    r.add_argument("--scenarios", default=",".join(SCENARIOS))
    r.add_argument("--impacts", type=int, default=64)
    r.add_argument("--shots", type=int, default=512)
    r.add_argument("--quiet", type=int, default=200_000)
    r.add_argument("--out", required=True)
    r.set_defaults(func=run)
    g = sub.add_parser("report")
    g.add_argument("runs")
    g.add_argument("--out", required=True)
    g.set_defaults(func=report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
