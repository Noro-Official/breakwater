import json
import math
from pathlib import Path

from breakwater_qec import physics_ranges

MAP = Path(__file__).resolve().parents[1] / "docs" / "results" / "robustness_map.json"


def test_anchored_verdicts_cover_constrained_axes():
    v = physics_ranges.anchored_verdicts(json.loads(MAP.read_text()))
    axes = {r["axis"] for r in v}
    assert {"duration_cap", "footprint", "report_scale"} <= axes
    dur = [r for r in v if r["axis"] == "duration_cap"]
    # the 2- and 5-round caps fall outside the measured range
    assert all(2 not in r["cells_in_range"] and 5 not in r["cells_in_range"] for r in dur)
    assert any(c is None or c == math.inf for r in dur for c in r["cells_in_range"])


def test_every_measurement_has_a_source():
    for m in physics_ranges.MEASUREMENTS:
        assert m.url.startswith("https://arxiv.org/") and m.source


def test_markdown_is_current():
    text = physics_ranges.markdown(json.loads(MAP.read_text()))
    assert (MAP.parent / "measured_ranges.md").read_text() == text
