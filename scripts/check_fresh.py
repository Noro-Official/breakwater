"""Compare a committed results page with a freshly generated one.

Text must match exactly. Numbers must match to within 1% of the largest magnitude on the same line. The
tolerance exists because within-event binomial resampling is chaotic in its success probability: a last-bit
difference in a probability (different CPU or BLAS kernel) can flip one simulated count, which moves a
bootstrap interval endpoint in its third significant figure. Point estimates use no resampling and are
unaffected in practice; a real change to the analysis moves numbers by far more than this.

Usage: python scripts/check_fresh.py committed.md fresh.md
"""

import re
import sys

NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def main(a_path: str, b_path: str) -> int:
    a, b = open(a_path).read().splitlines(), open(b_path).read().splitlines()
    if len(a) != len(b):
        print(f"line count differs: {len(a)} vs {len(b)}")
        return 1
    bad = 0
    for i, (x, y) in enumerate(zip(a, b), 1):
        if x == y:
            continue
        if NUM.sub("#", x) != NUM.sub("#", y):
            print(f"line {i}: text differs\n< {x}\n> {y}")
            bad += 1
            continue
        nx, ny = [float(v) for v in NUM.findall(x)], [float(v) for v in NUM.findall(y)]
        scale = max(abs(v) for v in nx + ny)
        if any(abs(u - v) > 0.01 * scale for u, v in zip(nx, ny)):
            print(f"line {i}: numbers differ beyond tolerance\n< {x}\n> {y}")
            bad += 1
    print("up to date" if not bad else f"{bad} line(s) differ")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:3]))
