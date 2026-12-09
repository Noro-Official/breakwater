import json

import pytest

pytest.importorskip("stim")


@pytest.fixture()
def run_folder(tmp_path):
    import copy

    from breakwater_qec.open_model import study

    c = copy.deepcopy(study.CONFIGS["cnot_d5_central"])
    c.update(d=3, w=1, events=3, shots=64)
    study.CONFIGS["_cert"] = c
    study.run("_cert", tmp_path, 0, 1)
    return tmp_path


def test_certify_and_verify(run_folder):
    from breakwater_qec import certify

    c = certify.certify(run_folder, "open_model")
    assert (run_folder / "summary.json").exists()
    assert certify.verify(run_folder, recompute=True)["valid"]
    # tamper with one block
    blk = sorted((run_folder / "_cert" / "blocks").glob("*.json"))[0]
    rows = json.loads(blk.read_text())
    rows["rows"][0]["hist"]["D0"][0] -= 1
    blk.write_text(json.dumps(rows))
    r = certify.verify(run_folder)
    assert not r["valid"] and any("changed file" in p for p in r["problems"])
    # an edited certificate is caught too
    blk.unlink()
    cert = json.loads((run_folder / certify.CERT_NAME).read_text())
    cert["files"] = [f for f in cert["files"] if not f["path"].endswith(blk.name)]
    (run_folder / certify.CERT_NAME).write_text(json.dumps(cert))
    assert any("edited" in p for p in certify.verify(run_folder)["problems"])
    assert c["chain_root"]


def test_compare_results_separates_intervals_from_points():
    from breakwater_qec.certify import compare_results

    a = {"diff": 1.0, "diff_ci95": [0.5, 1.5], "n": 3}
    b = {"diff": 1.0, "diff_ci95": [0.501, 1.5], "n": 3}
    c = compare_results(a, b)
    assert c["interval_bounds_differing"] == 1 and c["point_values_differing"] == 0
    assert abs(c["max_rel_interval"] - 0.001 / 1.0) < 1e-9  # shift / interval width
    assert compare_results(a, {**b, "diff": 1.1})["point_values_differing"] == 1
