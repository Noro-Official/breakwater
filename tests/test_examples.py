"""The tutorials in examples/ keep running (the two slower ones only with BREAKWATER_SLOW_EXAMPLES=1)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("stim")
pytest.importorskip("pymatching")
EX = Path(__file__).resolve().parents[1] / "examples"
SLOW = {"03_burst_aware_decoding.py", "04_benchmark.py"}


@pytest.mark.parametrize("name", sorted(p.name for p in EX.glob("[0-9]*.py")))
def test_example_runs(name, tmp_path):
    if name in SLOW and not os.environ.get("BREAKWATER_SLOW_EXAMPLES"):
        pytest.skip("slow example")
    env = dict(os.environ, PYTHONPATH=str(EX.parents[0] / "src"))
    r = subprocess.run(
        [sys.executable, str(EX / name)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=900
    )
    assert r.returncode == 0, r.stderr[-2000:]
