"""Burst-aware decoding on real shots: Google's public 2022 surface-code data.

    python benchmarks/google_2022.py --out runs/google_2022              # downloads the archive from Zenodo
    python benchmarks/google_2022.py --root FOLDER --out runs/google_2022

The data are those of "Suppressing quantum errors by scaling a surface code logical qubit" (Google Quantum AI, 2022),
Zenodo record 6804040. Every experiment with distance 3 or 5 and 25 rounds is decoded twice, on the same shots, by
correlated PyMatching and by Breakwater with no settings. The first half of each experiment only sets the threshold.

Fixed before the first run: the result is the exact McNemar test on the shots of all experiments together. "Fewer" or
"more" failures needs p < 0.05; anything else is reported as no resolved difference. Bursts are rare in these data, so
no resolved difference is the likely outcome. The result is to be published whatever it says.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

RECORD = "https://zenodo.org/api/records/6804040"


def download(folder: Path) -> Path:
    record = json.loads(urllib.request.urlopen(RECORD, timeout=60).read())
    for f in record["files"]:
        if f["key"].endswith(".zip"):
            path = folder / f["key"]
            print(f"downloading {f['key']} ({f['size'] / 1e6:.0f} MB)", flush=True)
            urllib.request.urlretrieve(f["links"]["self"], path)
            with zipfile.ZipFile(path) as z:
                z.extractall(folder)
            path.unlink()
    return folder


def experiments(root: Path) -> list[Path]:
    """Folders of distance-3 and distance-5 surface-code experiments with 25 rounds."""
    found = {p.parent for p in root.rglob("detection_events.b8")}
    return sorted(p for p in found if re.search(r"surface_code.*_d[35]_r25(_|$)", p.name))


def load(folder: Path):
    import stim

    circuit = stim.Circuit.from_file(folder / "circuit_noisy.stim")
    events = stim.read_shot_data_file(
        path=folder / "detection_events.b8", format="b8", num_detectors=circuit.num_detectors
    )
    flips = next(iter(sorted(folder.glob("obs_flips_actual.*"))))
    observables = stim.read_shot_data_file(
        path=flips, format=flips.suffix[1:], num_observables=circuit.num_observables
    )
    return circuit, np.asarray(events), np.asarray(observables)


def main() -> None:
    from breakwater_qec import trial

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="the unpacked archive; without it the archive is downloaded")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(a.root) if a.root else download(Path(tmp))
        folders = experiments(root)
        if not folders:
            raise SystemExit(f"no 25-round surface-code experiments under {root}")
        rows = []
        for f in folders:
            t = trial.run(*load(f))
            t.save(out / f.name)
            p = t.data["results"]["paired"]
            rows.append(
                {
                    "experiment": f.name,
                    "scored": t.data["shots"]["scored"],
                    "only_pymatching_failed": p["only_baseline_failed"],
                    "only_breakwater_failed": p["only_breakwater_failed"],
                    "burst_model_used": t.data["results"]["burst_shots"]["shots"],
                }
            )
            print(rows[-1], flush=True)
    b, c = (sum(r[k] for r in rows) for k in ("only_pymatching_failed", "only_breakwater_failed"))
    p = trial.mcnemar(b, c)
    verdict = "no resolved difference" if p >= 0.05 else "fewer failures" if b > c else "more failures"
    result = {"verdict": verdict, "only_pymatching_failed": b, "only_breakwater_failed": c, "p_value": p,
              "scored": sum(r["scored"] for r in rows), "experiments": rows}  # fmt: skip
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"\n**{verdict}** for Breakwater on {result['scored']:,} real shots: only PyMatching failed {b} times, only "
        f"Breakwater failed {c} times (exact McNemar p = {p:.2g})."
    )


if __name__ == "__main__":
    main()
