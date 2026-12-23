"""The trial kit gives the right answer on data where the answer is known, and leaks nothing."""

import json

import numpy as np
import pytest

stim = pytest.importorskip("stim")
pytest.importorskip("pymatching")

import breakwater_qec as bw  # noqa: E402
from breakwater_qec import cli, trial  # noqa: E402

TEMPLATE = trial.SYNTHETIC_BURST


@pytest.fixture(scope="module")
def data():
    return trial.synthetic_data(shots=60_000, burst_fraction=0.1, seed=3)


def test_mcnemar_is_exact():
    assert trial.mcnemar(0, 0) == 1 and trial.mcnemar(5, 5) == 1
    assert trial.mcnemar(0, 6) == pytest.approx(2 / 64) == trial.mcnemar(6, 0)


def test_help_is_found_where_bursts_are_and_the_report_holds_only_counts(data, tmp_path):
    c, det, obs = data
    t = trial.run(c, det, obs, burst=TEMPLATE)
    f = t.data["results"]["failures"]
    assert t.verdict == "Burst-aware decoding helped."
    assert f["Breakwater"] < f["PyMatching, correlated"] <= f["PyMatching"]
    pair, s = t.data["results"]["paired"], t.data["results"]["burst_shots"]
    assert f["PyMatching, correlated"] - f["Breakwater"] == (
        pair["only_baseline_failed"] - pair["only_breakwater_failed"]
    )
    # outside the switched shots both are the same decoder
    assert s["baseline_failures"] - s["breakwater_failures"] == f["PyMatching, correlated"] - f["Breakwater"]
    t.save(tmp_path)
    text = (tmp_path / "trial.json").read_text()

    def not_json(x):
        raise AssertionError(f"{x} is not valid JSON")

    assert json.loads(text, parse_constant=not_json) == t.data and len(text) < 4000
    assert t.data["template"]["duration"] is None  # unlimited
    assert "McNemar" in (tmp_path / "trial.md").read_text()


def test_no_bursts_gives_no_false_claim_at_the_stated_rate():
    c, _, _ = trial.synthetic_data(shots=10)
    claims = 0
    for seed in range(20):
        det, obs = c.compile_detector_sampler(seed=100 + seed).sample(4000, separate_observables=True)
        claims += trial.run(c, det, obs, burst=TEMPLATE).verdict != "No resolved difference."
    assert claims <= 3


def test_scored_shots_never_influence_the_settings(data):
    c, det, obs = data
    a = trial.run(c, det, obs, burst=TEMPLATE)
    flipped = obs.copy()
    flipped[len(obs) // 2 :] ^= True
    b = trial.run(c, det, flipped, burst=TEMPLATE)
    assert a.data["results"]["burst_shots"]["shots"] == b.data["results"]["burst_shots"]["shots"]
    assert a.data["template"] == b.data["template"]


def test_an_error_model_and_a_noisier_device(data):
    c, _, _ = data
    det, obs = trial.synthetic_data(shots=20_000, burst_fraction=0.0, seed=5)[1:]
    dem = c.detector_error_model(decompose_errors=True)
    t = trial.run(c, det, obs, burst=TEMPLATE, error_model=dem)
    assert t.data["error_model"] == "a supplied error model"
    named = dict(preset="willow_repetition_2024_fit", p_depol=0.05)
    with_dem = trial.run(c, det[:2000], obs[:2000], error_model=dem, **named)
    assert with_dem.data["template"] == trial.run(c, det[:2000], obs[:2000], **named).data["template"]
    assert 0.9 < t.data["noise_factor"] < 1.1
    for scale in ("0.0005", "0.00025"):  # the model understates the noise two and four times
        t = trial.run(stim.Circuit(str(c).replace("0.001", scale)), det, obs, burst=TEMPLATE)
        assert t.data["noise_factor"] == pytest.approx(0.001 / float(scale), rel=0.1)
        assert t.data["results"]["burst_shots"]["shots"] < 0.035 * t.data["shots"]["scored"]


def test_bad_input_is_explained(data):
    c, det, obs = data
    with pytest.raises(ValueError, match="events must be"):
        trial.run(c, det[:, 1:], obs)
    with pytest.raises(ValueError, match="observables must be"):
        trial.run(c, det, obs[1:])
    with pytest.raises(ValueError, match="too few shots"):
        trial.run(c, det[:150], obs[:150], burst=TEMPLATE)
    q, qo = c.compile_detector_sampler(seed=1).sample(2000, separate_observables=True)
    with pytest.raises(ValueError, match="no bursts were found"):
        trial.run(c, q, qo, fit=True)
    assert trial.run(c, q, qo).verdict == "No resolved difference."  # nothing named: search a range


def test_command_line_reads_stim_files(data, tmp_path, capsys):
    c, det, obs = data
    c.to_file(tmp_path / "c.stim")
    stim.write_shot_data_file(data=det, path=tmp_path / "d.b8", format="b8", num_detectors=c.num_detectors)
    stim.write_shot_data_file(data=obs, path=tmp_path / "o.01", format="01", num_measurements=1)
    args = ["trial", "--circuit", str(tmp_path / "c.stim"), "--events", str(tmp_path / "d.b8")]
    assert cli.main(args) == 2
    capsys.readouterr()
    args += ["--observables", str(tmp_path / "o.01"), "--preset", "willow_repetition_2024_fit"]
    args += ["--p-depol", "0.05", "--out", str(tmp_path / "out")]
    assert cli.main(args) == 0
    assert "Burst-aware decoding trial" in capsys.readouterr().out
    assert np.isfinite(json.loads((tmp_path / "out/trial.json").read_text())["results"]["paired"]["p_value"])
    assert bw.trial is trial
