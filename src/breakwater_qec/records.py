"""Per-event task outcomes, keyed by arm, decoder and logical input mode.

A *task* is one impact event simulated under one arm (a protection layout plus any intervention) and
decoded by one decoder for one logical input mode. Breakwater keeps each task's full four-bin outcome
histogram over shots, not only a failure rate, so that any endpoint can be computed and finite shots
within an event are never mistaken for an exact probability.

Histogram bin b counts shots whose logical-output error pattern is b = f0 + 2 f1, where f0 and f1 flag
errors on the first and second logical observables (PACER's convention in `p1core.run_trajectories`).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Key = tuple[str, str, str]  # (arm, decoder, mode)

# Endpoint name -> histogram bins counted as failures.
ENDPOINTS: dict[str, tuple[int, ...]] = {
    "any": (1, 2, 3),  # any logical output wrong (PACER's excess-risk endpoint)
    "obs0": (1, 3),  # first logical observable wrong
    "obs1": (2, 3),  # second logical observable wrong
}


class IntegrityError(ValueError):
    """Stored data does not match its recorded checksum, or a comparison is not paired."""


@dataclass
class TaskTable:
    """Outcome histograms for n events under every (arm, decoder, mode) key; missing tasks have shots 0."""

    n: int
    hist: dict[Key, np.ndarray]  # (n, 4) integer counts per key
    shots: dict[Key, np.ndarray]  # (n,) shots per key, 0 where the task is missing
    # Joint 'any output wrong' outcomes of two decoders on the SAME shots, keyed (arm, dec_a, dec_b, mode):
    # (n, 4) counts of [both right, only a wrong, only b wrong, both wrong]. Optional; needed for paired
    # decoder contrasts (`estimands.decoder_contrast`).
    joint: dict[tuple[str, str, str, str], np.ndarray] = field(default_factory=dict)

    def keys(self) -> list[Key]:
        return sorted(self.hist)

    def complete(self, key: Key) -> bool:
        return bool((self.shots[key] > 0).all())

    def risk(self, arm: str, decoder: str, mode: str, endpoint: str = "any") -> np.ndarray:
        """Per-event failure fraction for an endpoint ('any', 'obs0' or 'obs1'); NaN where missing."""
        key = (arm, decoder, mode)
        if key not in self.hist:
            raise KeyError(f"no tasks for arm={arm!r} decoder={decoder!r} mode={mode!r}")
        shots = self.shots[key]
        h = self.hist[key]
        if endpoint == "any":
            fails = shots - h[:, 0]
        else:
            fails = h[:, list(ENDPOINTS[endpoint])].sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(shots > 0, fails / shots, np.nan)

    def require_paired(self, keys: list[Key]) -> None:
        """Raises unless every key covers every event, so that a contrast compares the same events."""
        missing = {k: int((self.shots[k] <= 0).sum()) for k in keys if not self.complete(k)}
        if missing:
            raise IntegrityError(f"comparison is not event-paired; events missing per key: {missing}")

    # ------------------------------------------------------------------------------------------ builders
    @classmethod
    def _empty(cls, n: int) -> TaskTable:
        return cls(n=n, hist={}, shots={}, joint={})

    def _put_joint(self, arm: str, dec_a: str, dec_b: str, mode: str, e: int, cells: list[int]) -> None:
        """Records the joint table of one task; it must agree with both decoders' own histograms."""
        key = (arm, dec_a, dec_b, mode)
        if key not in self.joint:
            self.joint[key] = np.zeros((self.n, 4), dtype=np.int64)
        if self.joint[key][e].any():
            raise IntegrityError(f"duplicate joint table: event {e}, key {key}")
        c = [int(x) for x in cells]
        for dec, wrong in ((dec_a, c[1] + c[3]), (dec_b, c[2] + c[3])):
            k = (arm, dec, mode)
            if k in self.hist and self.shots[k][e] > 0:
                if sum(c) != self.shots[k][e] or wrong != self.shots[k][e] - self.hist[k][e, 0]:
                    raise IntegrityError(f"event {e}, {key}: joint table disagrees with {dec}'s histogram")
        self.joint[key][e] = c

    def _put(self, key: Key, e: int, hist: list[int], shots: int | None = None) -> None:
        if key not in self.hist:
            self.hist[key] = np.zeros((self.n, 4), dtype=np.int64)
            self.shots[key] = np.zeros(self.n, dtype=np.int64)
        if self.shots[key][e] != 0:
            raise IntegrityError(f"duplicate task: event {e}, key {key}")
        total = int(sum(hist))
        if shots is not None and int(shots) != total:
            raise IntegrityError(f"event {e}, key {key}: histogram sums to {total}, recorded shots {shots}")
        self.hist[key][e] = hist
        self.shots[key][e] = total

    @classmethod
    def from_pacer_blocks(
        cls, path: str | Path, n: int, manifest: dict[str, str] | None = None, manifest_prefix: str = ""
    ) -> TaskTable:
        """Reads a PACER `blocks.jsonl.gz` archive, verifying every block's checksum.

        Args:
            path: The gzipped JSON-lines file; each line holds one block's file name, SHA-256 and content.
            n: Number of events in the bank the blocks refer to.
            manifest: Optional {relative path: digest} from the publication package's checksum list. When
                given, every block must appear in it with the same digest, and no listed block may be absent.
            manifest_prefix: Path prefix of these blocks inside the manifest.

        Raises:
            IntegrityError: On any checksum mismatch, or when blocks are missing relative to the manifest.
        """
        with gzip.open(path, "rt", encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
        table = cls._empty(n)
        for rec in sorted(records, key=lambda r: r["file"]):
            raw = rec["content"].encode("utf-8")
            digest = hashlib.sha256(raw).hexdigest()
            if digest != rec["sha256"]:
                raise IntegrityError(f"block {rec['file']}: content does not match its recorded SHA-256")
            if manifest is not None and manifest.get(f"{manifest_prefix}{rec['file']}") != digest:
                raise IntegrityError(f"block {rec['file']}: not in the package manifest with this digest")
            for row in json.loads(raw)["rows"]:
                for dec, hist in row["hist"].items():
                    table._put((row["cond"], dec, row["mode"]), int(row["e"]), hist, row["shots"])
        if manifest is not None:
            listed = sum(1 for name in manifest if name.startswith(manifest_prefix))
            if listed != len(records):
                raise IntegrityError(f"{len(records)} blocks present; the manifest lists {listed}")
        return table

    @classmethod
    def from_count_csv(cls, path: str | Path, n: int, decoder: str) -> TaskTable:
        """Reads a PACER per-event count export (`per_event_counts.csv.gz`, count sweep of 6 Nov 2026).

        Its four `histogram_*` columns are read as bins 0-3; `any_output_failures` must equal shots - bin 0.
        """
        table = cls._empty(n)
        with gzip.open(path, "rt") as f:
            for row in csv.DictReader(f):
                hist = [int(row[c]) for c in ("histogram_00", "histogram_01", "histogram_10", "histogram_11")]
                shots = int(row["shots"])
                if shots - hist[0] != int(row["any_output_failures"]):
                    raise IntegrityError(
                        f"{row['condition']} event {row['event_index']}: "
                        "any_output_failures disagrees with the histogram"
                    )
                table._put(
                    (row["condition"], decoder, row["input_mode"]), int(row["event_index"]), hist, shots
                )
        return table

    @classmethod
    def from_population_export(
        cls, export: str | Path, n: int, decoders: dict[str, str] | None = None
    ) -> TaskTable:
        """Reads the d = 13 population decoder study export (`decoder_population_v1/export`).

        `histograms.csv` holds both decoders' four-bin histograms per (event, layout, mode). When
        `failure_bits.npy` is present, every task's packed per-shot bits must reproduce its histogram.

        Args:
            export: The export folder.
            n: Number of events in the study's bank.
            decoders: {column prefix: registered decoder name}; default {'D0C': 'D0C', 'FC': 'FC_comp'}.
        """
        export = Path(export)
        decoders = decoders or {"D0C": "D0C", "FC": "FC_comp"}
        with open(export / "histograms.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        bits_path = export / "failure_bits.npy"
        bits = np.load(bits_path) if bits_path.exists() else None
        table = cls._empty(n)
        for i, row in enumerate(rows):
            e = int(row["event"])
            hists = {name: [int(row[f"{pre}_h{k}"]) for k in range(4)] for pre, name in decoders.items()}
            shots = sum(next(iter(hists.values())))
            if bits is not None:
                b = np.unpackbits(bits[i])[: shots * 2 * len(decoders)].reshape(shots, len(decoders), 2)
                for j, name in enumerate(decoders.values()):
                    if np.bincount(b[:, j, 0] + 2 * b[:, j, 1], minlength=4).tolist() != hists[name]:
                        raise IntegrityError(
                            f"event {e}, {row['layout']}, {row['mode']}, {name}: "
                            "per-shot bits do not reproduce the histogram"
                        )
            for name, hist in hists.items():
                table._put((row["layout"], name, row["mode"]), e, hist)
            if bits is not None and len(decoders) == 2:
                names = list(decoders.values())
                wrong = np.asarray(b.any(axis=2), dtype=bool)
                cells = np.bincount(
                    wrong[:, 0].astype(int) + 2 * wrong[:, 1].astype(int), minlength=4
                ).tolist()
                table._put_joint(row["layout"], names[0], names[1], row["mode"], e, cells)
        return table


def read_checksum_list(path: str | Path) -> dict[str, str]:
    """Reads a `sha256sum`-style list into {relative path: digest}."""
    sums = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.strip().lstrip("*").removeprefix("./")] = digest
    return sums


def load_table(block_dir: str | Path, n: int) -> tuple[TaskTable, list[str], dict]:
    """TaskTable from block files, with integrity failures and per-arm seconds per task."""
    table = TaskTable._empty(n)
    failures: list[str] = []
    seconds: dict[str, list[float]] = {}
    files = sorted(Path(block_dir).glob("*.json"))
    if not files:
        failures.append(f"no block files in {block_dir}")
    for f in files:
        for r in json.loads(f.read_text())["rows"]:
            seconds.setdefault(r["arm"], []).append(float(r["sec"]))
            for dec, hist in r["hist"].items():
                try:
                    table._put(
                        (r["arm"], dec, r["mode"]), int(r["e"]), [int(x) for x in hist], int(r["shots"])
                    )
                except Exception as exc:  # duplicate task or count mismatch: a defect, never silently merged
                    failures.append(f"{f.name}: {exc}")
            for pair, cells in r.get("joint", {}).items():
                a, b = pair.split("|")
                try:
                    table._put_joint(r["arm"], a, b, r["mode"], int(r["e"]), cells)
                except Exception as exc:
                    failures.append(f"{f.name}: {exc}")
    return table, failures, {a: float(np.mean(v)) for a, v in seconds.items()}
