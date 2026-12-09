import json
from pathlib import Path

import pytest

from breakwater_qec import operations as ops

FIX = json.loads(
    (
        Path(__file__).parents[1] / "research/regeneration/fixtures/cnot_layout/pacer_cnot_layout.json"
    ).read_text()
)


@pytest.mark.parametrize("d", [3, 5, 9, 13])
def test_cnot_annotation_matches_pacer_layout(d):
    ref = FIX["distances"][str(d)]
    op = ops.cnot(d)
    assert len(op.sites) == ref["n_sites"]
    assert ops.canonical_tables(op) == ref["tables_sha256"]
    mine = sorted(
        [list(op.coordinates[q]), op.role[q], v] for dd in ops.typed_depth(op).values() for q, v in dd.items()
    )
    assert mine == ref["typed_depth"]


def test_typed_band_sizes():
    assert [len(ops.typed_band(ops.cnot(d), 5)) for d in (3, 9, 13)] == [16, 100, 140]


def test_two_patch_parity_is_the_cnot_zz_merge():
    c, p = ops.cnot(9), ops.parity_measurement(9, 2)
    a = {c.coordinates[q]: v for q, v in ops.typed_depth(c)["zz"].items() if c.region[q] in ("A", "C")}
    b = {p.coordinates[q]: v for q, v in ops.typed_depth(p)["merged"].items()}
    assert a == b


def test_measured_type_checks_keep_their_support():
    """Lattice surgery builds the measured product from new seam checks only, so no measured-type check changes."""
    for op in (ops.cnot(9), ops.parity_measurement(9, 3)):
        for m in ops.exposure_summary(op)["per_merge"].values():
            assert m["support_changes_at_boundaries"] == 0
            assert m["opposite_type_support_changes"] > 0


def test_json_roundtrip_and_validation():
    op = ops.parity_measurement(5, 3)
    back = ops.Operation.from_json(op.to_json())
    assert back.tables == op.tables and back.merges == op.merges
    bad = json.loads(op.to_json())
    bad["merges"][0]["rounds"] = [0, 20]
    with pytest.raises(ValueError):
        ops.Operation.from_json(json.dumps(bad))
