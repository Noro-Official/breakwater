"""Check Breakwater's headline numbers on your own machine.

    python scripts/reproduce.py            # a few minutes
    python scripts/reproduce.py --full     # adds distance 9; about an hour

Each line says what was claimed, what came out here and whether the two agree. Simulated failure rates are sampled
again and agree when they differ by less than four standard errors. Results that took hours are recomputed from the raw
counts in this repository. Exit status is 0 only if everything agrees. Needs `pip install -e ".[open]"`.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "benchmarks" / "baselines"), str(ROOT / "src")]

# README.md, "How much it helps": logical failures per shot under the strongest burst
CLAIMS = {5: (0.0195, 0.0150), 7: (0.00335, 0.00173), 9: (0.000346, 0.000129)}
PUBLISHED = ROOT / "benchmarks" / "baselines" / "surface.json"
RUNS = {5: 6, 7: 4, 9: 6}  # each up to 60,000 (d = 5) or 200,000 shots, with seeds of its own


def agree(claimed: float, claimed_shots: int, failures: int, shots: int) -> bool:
    """Whether a fresh count is within four standard errors of a published rate, which has its own error."""
    p = (claimed * claimed_shots + failures) / (claimed_shots + shots)
    return abs(failures / shots - claimed) <= 4 * math.sqrt(p * (1 - p) * (1 / shots + 1 / claimed_shots))


def decoding(d: int):
    import run  # benchmarks/baselines/run.py

    def ours(c):
        return c["code"] == "surface" and c["d"] == d and c["p_depol"] == 0.1

    case = next(c for c in run.cases() if ours(c))
    published = next(c for c in json.loads(PUBLISHED.read_text())["cases"] if ours(c))["results"]
    got = {k: {"failures": 0, "shots": 0} for k in ("matching_corr", "bw")}
    for i in range(1, RUNS[d] + 1):
        part = run.run_case(case | {"decoders": list(got), "seed": 10_000_000_000 * i})["results"]
        for k in got:
            for what in ("failures", "shots"):
                got[k][what] += part[k][what]
    for name, key, claim in zip(
        ("PyMatching", "Breakwater"), ("matching_corr", "bw"), CLAIMS[d], strict=True
    ):
        k, n = got[key]["failures"], got[key]["shots"]
        yield f"d = {d}, {name}", f"{claim:.3g}", f"{k / n:.3g}", agree(claim, published[key]["shots"], k, n)


def hold():
    from breakwater_qec.cli import main

    with redirect_stdout(io.StringIO()):
        code = main(["hold", "reproduce"])
    yield "hold the merge, from published counts", "matches", "matches" if not code else "differs", not code


def controller():
    from breakwater_qec.hold import policy

    folder = ROOT / "docs" / "results" / "hold_policy"
    r = json.loads(gzip.open(folder / "d9_strong_pause4.json.gz", "rt").read())
    s = policy.summarise(r, reps=2000)
    for key, claim in (("evidence, pause, hold @0.01", 0.70), ("count, hold @0.01", 0.39)):
        yield (
            f"hold benefit kept: {key}",
            f"{claim:.0%}",
            f"{s[key]['kept']:.0%}",
            abs(s[key]["kept"] - claim) < 0.01,
        )


def willow():
    from breakwater_qec import burst_presets

    c = burst_presets.catalogue("willow_repetition_2024")
    n, tau = len(c["events"]), c["summary"]["decay_us_calibrated"]
    yield "bursts found in Google's 2024 data", "10", str(n), n == 10
    yield "their decay time (us)", "517", f"{tau:.0f}", round(tau) == 517


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also sample distance 9 (about an hour)")
    a = ap.parse_args()
    try:
        import breakwater_qec._core  # noqa: F401
    except ImportError:
        raise SystemExit(
            "Breakwater's compiled core is missing; the published numbers need it. Install a C compiler and run "
            '`pip install -e ".[open]"` again.'
        ) from None
    checks = [hold, controller, willow, lambda: decoding(5), lambda: decoding(7)]
    if a.full:
        checks.append(lambda: decoding(9))
    print(f"{'result':52s} {'claimed':>10s} {'here':>10s}")
    good, t = True, time.time()
    for check in checks:
        for what, claim, here, ok in check():
            good &= ok
            print(f"{what:52s} {claim:>10s} {here:>10s}  {'agrees' if ok else 'DOES NOT AGREE'}", flush=True)
    print(f"\n{'Everything agrees' if good else 'Something does not agree'} ({time.time() - t:.0f} s).")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
