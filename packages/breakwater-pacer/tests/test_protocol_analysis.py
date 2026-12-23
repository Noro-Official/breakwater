"""The shared protocol analysis must reproduce the archived d = 9 confirmatory result exactly.

The shards live on the `results` branch (confirm/dur5). CI checks them out and sets BREAKWATER_DUR5_DIR;
locally the test is skipped unless that variable points at the folder.
"""

import json
import os
from pathlib import Path

import pytest
from breakwater_pacer import rerun
from breakwater_pacer.archive import find_archive
from breakwater_pacer.protocol_analysis import decide

DUR5 = os.environ.get("BREAKWATER_DUR5_DIR")


@pytest.mark.skipif(not DUR5, reason="set BREAKWATER_DUR5_DIR to the results branch's confirm/dur5")
def test_reproduces_the_archived_confirmatory_result():
    d = Path(DUR5)
    archive = find_archive(None)
    if archive is None:
        pytest.skip("PACER archive not available")
    prot = json.loads((d / "protocol.json").read_text())
    r = rerun.analyze(
        prot, sorted((d / "shards").glob("*.json")), d / "dur5_events.npz", archive / "quiet_d9.json"
    )
    ref = json.loads((d / "dur5_confirmatory_result.json").read_text())
    assert json.loads(json.dumps(r)) == ref


def test_decision_rule():
    rule = {"interval_above_zero": "up", "interval_below_zero": "down", "otherwise": "neither"}
    assert decide(rule, {"diff_ci95": [0.1, 0.2]}) == "up"
    assert decide(rule, {"diff_ci95": [-0.2, -0.1]}) == "down"
    assert decide(rule, {"diff_ci95": [-0.1, 0.1]}) == "neither"
