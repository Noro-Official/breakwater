"""Reads PACER's archived cohorts into Breakwater types.

The archive is the `data/p1_archive` folder of the PACER reproducibility repository
(Noro-Official/lattice-surgery-burst-protection, Zenodo 10.5281/zenodo.24046121). Breakwater never
copies that data; it reads it from a checkout, verifying every block against the package checksums.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from breakwater_qec.events import EventBank
from breakwater_qec.records import TaskTable, read_checksum_list

ENV_VAR = "BREAKWATER_PACER_ARCHIVE"
POPULATION_ENV_VAR = "BREAKWATER_POPULATION_EXPORT"
PACKAGE_PREFIX = "experiments/pacer_p1/results/"


def find_archive(path: str | Path | None = None) -> Path | None:
    """Locates `data/p1_archive`: an explicit path, then $BREAKWATER_PACER_ARCHIVE, then a sibling checkout."""
    candidates = [path, os.environ.get(ENV_VAR)]
    here = Path(__file__).resolve()
    candidates += [p / "lattice-surgery-burst-protection" for p in here.parents[2:5]]
    for c in candidates:
        if not c:
            continue
        c = Path(c)
        for sub in (c, c / "data" / "p1_archive"):
            if (sub / "PACKAGE_SHA256SUMS.txt").is_file():
                return sub
    return None


@dataclass
class Cohort:
    """One archived simulation cohort: its study definition, event bank and per-event task counts."""

    name: str
    study: dict
    bank: EventBank
    table: TaskTable

    @property
    def d(self) -> int:
        return int(self.study["d"])

    def tm(self, arm: str) -> int:
        return next(int(c["tm"]) for c in self.study["conditions"] if c["name"] == arm)


def load_cohort(archive: Path, name: str) -> Cohort:
    """Loads `precision_d9`, `precision_d13` or `regime`, verifying every block checksum."""
    folder = archive / name
    study = json.loads((folder / "study.json").read_text())
    bank = EventBank.from_npz(archive / "events" / study["events_file"])
    manifest = read_checksum_list(archive / "PACKAGE_SHA256SUMS.txt")
    table = TaskTable.from_pacer_blocks(
        folder / "blocks.jsonl.gz", bank.n, manifest, manifest_prefix=f"{PACKAGE_PREFIX}{name}/blocks/"
    )
    return Cohort(name=name, study=study, bank=bank, table=table)


def find_population_export(path: str | Path | None = None) -> Path | None:
    """Locates the d = 13 population study export: an explicit path, then $BREAKWATER_POPULATION_EXPORT.

    The export lives on the `pacer-calext-d13-mechanism` branch of the PACER research repository,
    under `decoder_population_v1/export`; it is not yet in the public reproducibility package.
    """
    for c in (path, os.environ.get(POPULATION_ENV_VAR)):
        if not c:
            continue
        c = Path(c)
        for sub in (c, c / "export", c / "decoder_population_v1" / "export"):
            if (sub / "histograms.csv").is_file() and (sub / "event_bank_98501_weights.npz").is_file():
                return sub
    return None
