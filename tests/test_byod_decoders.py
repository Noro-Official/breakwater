import json
from pathlib import Path

import numpy as np
import pytest

from breakwater_qec.byod import Replay, score
from breakwater_qec.byod_decoders import build, matching_basis_detectors, parse_spec, quiet_model, run

MITTEN = Path(__file__).resolve().parents[1] / "benchmarks" / "byod" / "mitten_persistent_v1"


def test_parse_spec():
    assert parse_spec("bposd") == {"builtin": "bposd", "max_iter": 8}
    assert parse_spec("bplsd") == {"builtin": "bplsd", "max_iter": 32}
    assert parse_spec("bplsd,max_iter=1000,bits_per_step=2") == {
        "builtin": "bplsd",
        "max_iter": 1000,
        "bits_per_step": 2,
    }
    assert parse_spec("bplsd,osd_order=2")["lsd_order"] == 2
    assert parse_spec("pkg.mod:make") == {"import": "pkg.mod:make"}
    for bad in ("bplsd,max_iter", "bplsd,colour=red", "bposd,max_iter=0", "nonsense", "pkg.mod:make,x=1"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_matching_basis_detectors():
    x = matching_basis_detectors("X", 960)
    z = matching_basis_detectors("Z", 960)
    assert len(x) == len(z) == 600
    assert x[:120].tolist() == list(range(120)) and z[:120].tolist() == list(range(120))
    assert 120 in x and 120 not in z and 240 in z
    with pytest.raises(ValueError):
        matching_basis_detectors("X", 961)


def test_quiet_model_and_builtins():
    stim = pytest.importorskip("stim")
    pytest.importorskip("ldpc")
    c = stim.Circuit.generated(
        "repetition_code:memory", distance=5, rounds=3, after_clifford_depolarization=0.01
    )
    keep = np.arange(c.num_detectors)
    H, L, pri = quiet_model(c, keep, c.num_observables)
    assert H.shape[0] == c.num_detectors and H.shape[1] == L.shape[1] == len(pri)
    assert np.all((pri > 0) & (pri < 0.5))
    det, obs = c.compile_detector_sampler(seed=3).sample(200, separate_observables=True)
    for spec in ("bposd", "bplsd", "bplsd,max_iter=50"):
        dec = build(parse_spec(spec), H, pri)
        wrong = 0
        for s, o in zip(det.astype(np.uint8), obs):
            v = np.flatnonzero(dec.decode(s))
            assert np.array_equal(np.asarray(H[:, v].sum(axis=1)).ravel() % 2, s)
            wrong += np.any(L[:, v].sum(axis=1) % 2 != o)
        assert wrong < 20


def test_run_mitten_plumbing(tmp_path, monkeypatch):
    pytest.importorskip("stim")
    (tmp_path / "zero_decoder.py").write_text(
        "import numpy as np\n"
        "class Zero:\n"
        "    def __init__(self, H, priors):\n"
        "        self.n = H.shape[1]\n"
        "    def decode(self, s):\n"
        "        return np.zeros(self.n, np.uint8)\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    archives, timing = run(MITTEN, {"zero": "zero_decoder:Zero"}, events=2, jobs=1)
    replay = Replay(MITTEN)
    arc = archives["zero"]
    path = tmp_path / "zero.npz"
    np.savez_compressed(path, **arc)
    # Only records with an empty syndrome are accepted; the rest are abstentions, never failures.
    assert timing["records_per_decoder"] == 2 * 2 * int(np.prod(replay.shape[1:]))
    rejected = timing["decoders"]["zero"]["syndrome_mismatches"]
    assert 0 < rejected < timing["records_per_decoder"]
    assert sum(int(arc[b + "_accept"].sum()) for b in "XZ") == timing["records_per_decoder"] - rejected
    report = score(replay, path, reps=200)
    assert report["dataset_id"] == replay.dataset_id
    assert json.dumps(timing)
