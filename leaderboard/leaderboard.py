"""Take part in the burst-decoding leaderboard, or score it.

    python leaderboard/leaderboard.py dev my_decoder.py            # try your decoder on shots with known answers
    python leaderboard/leaderboard.py predict my_decoder.py --name my-decoder
    python leaderboard/leaderboard.py check leaderboard/entries/my-decoder
    python leaderboard/leaderboard.py score --answers ANSWERS      # maintainer: needs the sealed answers

my_decoder.py defines `make_decoder(circuit)`, which returns an object with `decode_batch(events)`: a boolean array
(shots, detectors) in, the predicted flip of the logical observable for each shot out.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "tasks" / "index.json").read_text())
BASELINE = "pymatching-correlated"
START, END = "<!-- table -->", "<!-- /table -->"


def load(task: str, split: str) -> dict[str, np.ndarray]:
    z = dict(np.load(HERE / "tasks" / task / f"{split}.npz"))
    z["events"] = np.unpackbits(z["events"], axis=1, count=TASKS["tasks"][task]["detectors"]).astype(bool)
    return z


def circuit(task: str):
    import stim

    return stim.Circuit.from_file(HERE / "tasks" / task / "circuit.stim")


def factory(path: str):
    spec = importlib.util.spec_from_file_location("entry_decoder", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while it loads
    spec.loader.exec_module(module)
    return module.make_decoder


def decode(make, task: str, split: str) -> tuple[np.ndarray, float, dict]:
    data = load(task, split)
    decoder = make(circuit(task))
    t = time.perf_counter()
    guess = (
        np.asarray(decoder.decode_batch(data["events"])).reshape(len(data["events"]), -1)[:, 0].astype(bool)
    )
    return guess, 1e6 * (time.perf_counter() - t) / len(guess), data


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for b and c discordant shots."""
    from scipy.stats import binomtest

    return float(binomtest(b, b + c).pvalue) if b + c else 1.0


def wilson(k: int, n: int) -> tuple[float, float]:
    z, p = 1.96, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), mid + half


def check(folder: Path) -> dict:
    """The entry's description, once its files have the right names and sizes."""
    entry = json.loads((folder / "entry.json").read_text())
    missing = [k for k in ("name", "authors", "method", "link") if k not in entry]
    if missing:
        raise SystemExit(f"{folder}: entry.json lacks {', '.join(missing)}")
    for task, t in TASKS["tasks"].items():
        size = (folder / f"{task}.b8").stat().st_size if (folder / f"{task}.b8").exists() else -1
        if size != math.ceil(t["test"] / 8):
            raise SystemExit(f"{folder}: {task}.b8 must hold {t['test']} predictions, one bit each")
    return entry


def read(folder: Path, task: str) -> np.ndarray:
    raw = np.fromfile(folder / f"{task}.b8", np.uint8)
    return np.unpackbits(raw, count=TASKS["tasks"][task]["test"], bitorder="little").astype(bool)


def cmd_dev(a) -> None:
    for task in TASKS["tasks"]:
        guess, us, data = decode(factory(a.decoder), task, "dev")
        wrong, hit = guess != data["answers"], data["burst"]
        print(f"{task}: {wrong[hit].sum()} failures in {hit.sum()} shots with a burst, "
              f"{wrong[~hit].sum()} in {(~hit).sum()} without, {us:.0f} us per shot")  # fmt: skip


def cmd_predict(a) -> None:
    out = HERE / "entries" / a.name
    out.mkdir(parents=True, exist_ok=True)
    speed = {}
    for task in TASKS["tasks"]:
        guess, us, _ = decode(factory(a.decoder), task, "test")
        np.packbits(guess, bitorder="little").tofile(out / f"{task}.b8")
        speed[task] = round(us, 1)
    path = out / "entry.json"
    entry = (
        json.loads(path.read_text())
        if path.exists()
        else {"name": a.name, "authors": "", "method": "", "link": ""}
    )
    path.write_text(json.dumps(entry | {"us_per_shot": speed}, indent=1) + "\n")
    print(f"Wrote {out}. Fill in {path.name}, then open a pull request that adds this folder.")


def cmd_check(a) -> None:
    print(f"{check(Path(a.folder))['name']}: files are complete")


def cmd_score(a) -> None:
    raw = Path(a.answers).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TASKS["answers_sha256"]:
        raise SystemExit("these are not the sealed answers for this version of the tasks")
    sealed = np.load(a.answers)
    folders = sorted(p for p in (HERE / "entries").iterdir() if (p / "entry.json").exists())
    entries = {p.name: check(p) for p in folders}
    if BASELINE not in entries:
        raise SystemExit(f"the baseline entry {BASELINE} is missing")
    results: dict = {}
    for task in TASKS["tasks"]:
        truth, burst = sealed[f"{task}/answers"], sealed[f"{task}/burst"]
        base = read(HERE / "entries" / BASELINE, task) != truth
        guesses = {k: read(HERE / "entries" / k, task) for k in entries} | {"told": sealed[f"{task}/told"]}
        for k, g in guesses.items():
            wrong = g != truth
            results.setdefault(k, {})[task] = {
                "failures": int(wrong.sum()),
                "with_burst": int(wrong[burst].sum()),
                "without_burst": int(wrong[~burst].sum()),
                "p_against_baseline": mcnemar(int((wrong & ~base).sum()), int((base & ~wrong).sum())),
            }
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    text = (HERE / "README.md").read_text()
    head, rest = text.split(START)
    (HERE / "README.md").write_text(
        head + START + "\n" + table(results, entries) + "\n" + END + rest.split(END)[1]
    )
    print(table(results, entries))


def table(results: dict, entries: dict) -> str:
    """Entries ranked by the mean, over tasks, of failures relative to correlated PyMatching."""
    tasks = list(TASKS["tasks"])
    rel = lambda k, t: results[k][t]["failures"] / results[BASELINE][t]["failures"]
    score = lambda k: float(np.mean([rel(k, t) for t in tasks]))
    lines = [
        "| | decoder | score | " + " | ".join(f"`{t}`" for t in tasks) + " |",
        "|---:|---|---:|" + "---:|" * len(tasks),
    ]
    ranked = sorted((k for k in results if k != "told"), key=score)
    for i, k in enumerate(ranked + ["told"], 1):
        cells = []
        for t in tasks:
            n = TASKS["tasks"][t]["test"]
            r = results[k][t]
            lo, hi = wilson(r["failures"], n)
            star = "\\*" if k != BASELINE and r["p_against_baseline"] < 0.01 else ""
            cells.append(f"{r['failures'] / n:.2%}{star} ({lo:.2%} to {hi:.2%})")
        if k == "told":
            name, place = "Correlated matching told each burst (reference, not an entry)", ""
        else:
            e = entries[k]
            name, place = f"[{e['name']}]({e['link']}), {e['authors']}", str(i)
        lines.append(f"| {place} | {name} | {score(k):.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    for name, func, args in (
        ("dev", cmd_dev, ["decoder"]),
        ("predict", cmd_predict, ["decoder", "--name"]),
        ("check", cmd_check, ["folder"]),
        ("score", cmd_score, ["--answers"]),
    ):
        p = sub.add_parser(name)
        for x in args:
            p.add_argument(x, **({"required": True} if x.startswith("--") else {}))
        p.set_defaults(func=func)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
