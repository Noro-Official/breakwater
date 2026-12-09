"""Reading recorded experiments: archive discovery, shot-file formats, and parallel helpers.

An archive is a folder tree in which each experiment folder holds a Stim circuit and its detection events,
as in Google's Zenodo QEC releases:

    root/.../sample_00/circuit_noisy.stim       (or any *.stim; "noisy" preferred when there are several)
    root/.../sample_00/circuit_ideal.stim       (optional: the noiseless circuit, for injection tests)
    root/.../sample_00/detection_events.b8      (or .01 or .dets)
    root/.../sample_00/obs_flips_actual.b8      (optional: recorded logical outcomes)

`archive(root)` lists them in a fixed order. Shot files may be Stim's b8, 01 or dets formats
(`read_events`). `pmap` runs a function over items in worker processes; functions and arguments must be
picklable, and on Windows a script that uses workers needs the usual `if __name__ == "__main__":` guard.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

EVENT_SUFFIXES = (".b8", ".01", ".dets")


@dataclass(frozen=True)
class Experiment:
    name: str  # path of the folder relative to the archive root
    folder: Path
    circuit: Path
    events: Path
    ideal: Path | None = None
    obs_actual: Path | None = None

    @property
    def basis(self) -> str | None:
        """'X' or 'Z' when a path component names it (Google's archives use X/ and Z/ folders)."""
        for part in Path(self.name).parts:
            if part in ("X", "Z"):
                return part
        return None


def archive(root: str | Path) -> list[Experiment]:
    """Every experiment folder under root: one with a circuit and a detection-events file."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder")
    out = []
    for d in sorted({p.parent for p in root.rglob("*.stim")}):
        stims = sorted(d.glob("*.stim"))
        ideal = [c for c in stims if "ideal" in c.name]
        rest = [c for c in stims if "ideal" not in c.name]
        noisy = [c for c in rest if "noisy" in c.name]
        circuits = noisy or rest
        events = sorted(p for s in EVENT_SUFFIXES for p in d.glob(f"detection_events*{s}"))
        if not circuits or not events:
            continue
        obs = sorted(p for s in (".b8", ".01") for p in d.glob(f"obs_flips_actual*{s}"))
        out.append(
            Experiment(
                d.relative_to(root).as_posix(),
                d,
                circuits[0],
                events[0],
                ideal[0] if ideal else None,
                obs[0] if obs else None,
            )
        )
    if not out:
        raise FileNotFoundError(
            f"no experiments under {root}: each needs a *.stim circuit and a detection_events "
            f"file ({', '.join(EVENT_SUFFIXES)}) in the same folder"
        )
    return out


def iter_dets(path: str | Path, num_detectors: int, chunk_shots: int = 20000) -> Iterator[np.ndarray]:
    """Stream a Stim 'dets' file: one line per shot, 'shot' followed by D<k> (and L<k>) tokens."""
    buf = []
    with open(path) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] != "shot":
                raise ValueError(f"{path}: a dets line must start with 'shot', got {t[0]!r}")
            row = np.zeros(num_detectors, bool)
            for tok in t[1:]:
                if tok[0] == "D":
                    k = int(tok[1:])
                    if k >= num_detectors:
                        raise ValueError(f"{path}: detector D{k} beyond the circuit's {num_detectors}")
                    row[k] = True
            buf.append(row)
            if len(buf) == chunk_shots:
                yield np.array(buf)
                buf = []
    if buf:
        yield np.array(buf)


def read_events(path: str | Path, num_detectors: int, chunk_shots: int = 20000) -> Iterator[np.ndarray]:
    """Detection events in chunks of shots, from a b8, 01 or dets file (by suffix)."""
    from .burst_fit import iter_b8

    p = Path(path)
    if p.suffix == ".b8":
        rec = (num_detectors + 7) // 8
        if p.stat().st_size % rec:
            raise ValueError(
                f"{p}: size is not a whole number of {rec}-byte shots for {num_detectors} detectors"
            )
        return iter_b8(p, num_detectors, chunk_shots)
    if p.suffix == ".01":
        return _checked_01(p, num_detectors, chunk_shots)
    if p.suffix == ".dets":
        return iter_dets(p, num_detectors, chunk_shots)
    raise ValueError(f"{p}: unknown shot format; use {', '.join(EVENT_SUFFIXES)}")


def _checked_01(p: Path, num_detectors: int, chunk_shots: int) -> Iterator[np.ndarray]:
    from .burst_fit import iter_01

    for ch in iter_01(p, chunk_shots):
        if ch.shape[1] != num_detectors:
            raise ValueError(f"{p}: {ch.shape[1]} bits per shot, the circuit has {num_detectors} detectors")
        yield ch


def count_shots(path: str | Path, num_detectors: int) -> int:
    p = Path(path)
    if p.suffix == ".b8":
        return p.stat().st_size // ((num_detectors + 7) // 8)
    with open(p) as f:
        return sum(1 for line in f if line.strip())


def sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        seen = 0
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
            seen += len(b)
            if limit is not None and seen >= limit:
                break
    return h.hexdigest()


def pmap(fn: Callable, items: Iterable, workers: int = 1, progress: bool = False, label: str = "") -> list:
    """[fn(x) for x in items], in `workers` processes when workers > 1, in order. With progress, a line per
    finished item goes to stderr."""
    items = list(items)
    t0 = time.time()

    def tick(i):
        if progress:
            print(
                f"[{label or 'breakwater'}] {i}/{len(items)} done ({time.time() - t0:.0f} s)",
                file=sys.stderr,
                flush=True,
            )

    if workers <= 1 or len(items) <= 1:
        out = []
        for i, x in enumerate(items, 1):
            out.append(fn(x))
            tick(i)
        return out
    from concurrent.futures import ProcessPoolExecutor

    out = []
    with ProcessPoolExecutor(max_workers=min(workers, len(items))) as ex:
        for i, r in enumerate(ex.map(fn, items), 1):
            out.append(r)
            tick(i)
    return out


def scan(job: tuple) -> dict:
    """Search one experiment's events (a worker for diagnose over an archive). job = (circuit path, events
    path, FitConfig, cycle_time_s, chunk_shots, max_events). Returns the experiment's summary, its events
    without curves, their curves, rounds and shots."""
    import stim

    from .burst_fit import BurstFinder, DetectorGrid, summarize

    cpath, epath, cfg, cycle_s, chunk_shots, max_events = job
    c = stim.Circuit.from_file(str(cpath))
    g = DetectorGrid.from_circuit(c)
    f = BurstFinder(g, cfg)
    n, stopped, t0 = 0, False, time.time()
    for ch in read_events(epath, c.num_detectors, chunk_shots):
        f.feed(ch)
        n += len(ch)
        if max_events is not None and len(f.events) > max_events:
            stopped = True
            break
    evs = [e for e in f.finish() if e.tau_rounds is not None]
    s = summarize(evs, f.total_rounds, n, g, f.p0, cycle_s)
    events = [asdict(e) for e in evs]
    curves = [e.pop("curve") for e in events]
    return {
        "summary": {k: v for k, v in s.items() if k != "event_list"},
        "events": events,
        "curves": curves,
        "rounds": int(f.total_rounds),
        "shots": int(n),
        "stopped": stopped,
        "seconds": time.time() - t0,
        "p0": f.p0.tolist() if f.p0 is not None else None,
    }


def cfg_key(cfg) -> str:
    """A short hash of a FitConfig, to tell whether a checkpoint was made with the same settings."""
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]
