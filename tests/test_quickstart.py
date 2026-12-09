"""The quickstart runs fast without Stim, and its notebook matches the script."""

import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_runs_quickly(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    t = time.time()
    r = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "00_quickstart.py")],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "certificate valid: True" in r.stdout
    if importlib.util.find_spec("stim") is None:
        assert time.time() - t < 60


def test_notebook_matches_script():
    spec = importlib.util.spec_from_file_location("mk", ROOT / "scripts" / "make_notebook.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    src = (ROOT / "examples" / "00_quickstart.py").read_text()
    assert (ROOT / "examples" / "00_quickstart.ipynb").read_text() == mk.render(src)
