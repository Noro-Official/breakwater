"""Adapt one public Stim b8 outcome/prediction set into the challenge scorer."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def bits(path: Path, expected: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} one-observable bytes, got {len(raw)}")
    return np.unpackbits(raw, bitorder="little")[:expected]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--truth", type=Path, required=True, help="obs_flips_actual.b8")
    ap.add_argument("--decoder", action="append", required=True, help="name=obs_flips_predicted.b8")
    ap.add_argument("--scorer", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--profile-id", default="willow_d7_q6_7_X_r250")
    ap.add_argument("--block-shots", type=int, default=1000)
    args = ap.parse_args()
    truth = bits(args.truth, args.truth.stat().st_size)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    labels = args.work_dir / "willow_d7_labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["record_id", "block_id", "profile_id", "split", "true_logical"])
        for i, bit in enumerate(truth):
            w.writerow([f"willow_d7_x_r250_{i:05d}", f"shot_block_{i // args.block_shots:03d}",
                        args.profile_id, "public_reference", str(int(bit))])

    scored = []
    for item in args.decoder:
        name, path_s = item.split("=", 1)
        pred_path = Path(path_s)
        predictions = bits(pred_path, len(truth))
        pred_csv = args.work_dir / f"{name}_predictions.csv"
        with pred_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["record_id", "predicted_logical", "runtime_ms"])
            for i, bit in enumerate(predictions):
                w.writerow([f"willow_d7_x_r250_{i:05d}", str(int(bit)), ""])
        result_path = args.out_dir / f"{name}.json"
        subprocess.run([sys.executable, str(args.scorer), "--labels", str(labels),
                        "--predictions", str(pred_csv), "--out", str(result_path)], check=True)
        scored.append({"decoder_record": name, "prediction_source": str(pred_path.resolve()),
                       "score_file": result_path.name, "provenance": "dataset-shipped prediction stream"})
    manifest = {
        "dataset_uri": "https://zenodo.org/records/13273331",
        "dataset_archive": "google_105Q_surface_code_d3_d5_d7.zip",
        "license": "CC BY 4.0",
        "profile_id": args.profile_id,
        "records": int(len(truth)),
        "temporal_ordering": "assumed for 1000-shot block clusters; supported but not guaranteed by release ordering",
        "runtime_ms": None,
        "scores": scored,
        "interpretation": "public dataset baseline evaluation example; not a launched challenge and not an independently built decoder evaluation",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
