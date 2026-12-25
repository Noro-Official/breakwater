"""Copy the shots around Google's ten Willow bursts into one small file, so that they can be decoded anywhere.

    python research/experiments/burst_fit/extract_bursts.py google_72Q_repetition_code_d29 --out willow_bursts.npz

ROOT is the unzipped d = 29 repetition-code archive (Zenodo 10.5281/zenodo.13273331, CC-BY-4.0), the folder that holds
X/sample_02 and the others. For each burst in `burst_presets.catalogue("willow_repetition_2024")` it saves the shots from
2 before the burst to 6 after its start, and `--quiet` ordinary shots of the same experiment, evenly spaced and at least 20
shots away from any burst. Only these shots are read, so it takes seconds, not the hours of the search.

The file holds, for each experiment NAME (such as X/sample_02):

    NAME|detectors, NAME|observables     bit-packed shots (little-endian), burst shots first, then ordinary ones
    NAME|shot                            each row's position in the archive
    NAME|kind                            1 for a burst shot, 0 for an ordinary one
    NAME|circuits                        the text of every .stim file in the folder, as JSON {file name: text}
    index                                the catalogue entries and the sizes, as JSON
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from breakwater_qec import burst_presets
from breakwater_qec.burst_fit import DetectorGrid

BEFORE, AFTER, CLEAR = 2, 6, 20


def packed(path: Path, bits: int, shots: np.ndarray) -> np.ndarray:
    """Those shots of a Stim b8 file, still packed."""
    record = (bits + 7) // 8
    if path.stat().st_size % record:
        raise SystemExit(f"{path}: size is not a whole number of {record}-byte shots")
    return np.asarray(np.memmap(path, np.uint8, mode="r").reshape(-1, record)[shots])


def one(folder: Path, pattern: str) -> Path:
    found = sorted(folder.glob(pattern))
    if len(found) != 1:
        raise SystemExit(f"{folder}: expected one {pattern}, found {[f.name for f in found]}")
    return found[0]


def extract(root: Path, events: list[dict], quiet: int) -> dict:
    import stim

    out, index = {}, []
    for name in sorted({e["experiment"] for e in events}):
        folder = root / name
        if not folder.is_dir():
            raise SystemExit(
                f"{folder} does not exist: give the folder that holds X/sample_02 and the others"
            )
        circuits = {p.name: p.read_text() for p in sorted(folder.glob("*.stim"))}
        if not circuits:
            raise SystemExit(f"{folder}: no .stim file")
        c = stim.Circuit(next(iter(circuits.values())))
        rounds = DetectorGrid.from_circuit(c).rounds
        det, obs = one(folder, "detection_events*.b8"), one(folder, "obs_flips_actual*.b8")
        n = det.stat().st_size // ((c.num_detectors + 7) // 8)
        if obs.stat().st_size // ((c.num_observables + 7) // 8) != n:
            raise SystemExit(f"{folder}: {det.name} and {obs.name} hold different numbers of shots")
        mine = [e for e in events if e["experiment"] == name]
        near = {e["first_round"] // rounds for e in mine}
        burst = sorted({k for s in near for k in range(max(0, s - BEFORE), min(n, s + AFTER + 1))})
        spread = np.unique(np.linspace(0, n - 1, quiet).astype(int)) if quiet else np.zeros(0, int)
        calm = [int(k) for k in spread if all(abs(int(k) - s) >= CLEAR for s in near)]
        rows = np.array(burst + calm, int)
        out[f"{name}|detectors"] = packed(det, c.num_detectors, rows)
        out[f"{name}|observables"] = packed(obs, c.num_observables, rows)
        out[f"{name}|shot"] = rows
        out[f"{name}|kind"] = np.r_[np.ones(len(burst), np.uint8), np.zeros(len(calm), np.uint8)]
        out[f"{name}|circuits"] = np.array(json.dumps(circuits))
        index.append(
            dict(
                experiment=name,
                shots=n,
                rounds=rounds,
                detectors=c.num_detectors,
                observables=c.num_observables,
                bursts=mine,
            )
        )
        print(
            f"{name}: {n:,} shots of {rounds} rounds, kept {len(burst)} around the burst and {len(calm)} ordinary",
            flush=True,
        )
    out["index"] = np.array(json.dumps(index))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, default=Path("willow_bursts.npz"))
    ap.add_argument("--quiet", type=int, default=400, help="ordinary shots per experiment")
    a = ap.parse_args()
    events = burst_presets.catalogue("willow_repetition_2024")["events"]
    np.savez_compressed(a.out, **extract(a.root, events, a.quiet))
    print(f"wrote {a.out} ({math.ceil(a.out.stat().st_size / 1e6)} MB)")


if __name__ == "__main__":
    main()
