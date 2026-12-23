"""Stored-data golden tests against PACER's archived cohort analyses.

Needs a checkout of Noro-Official/lattice-surgery-burst-protection, found through
$BREAKWATER_PACER_ARCHIVE or as a sibling folder; skipped otherwise.
"""

import gzip
import json
import shutil

import pytest
from breakwater_pacer import golden
from breakwater_pacer.archive import find_archive, find_population_export, load_cohort

from breakwater_qec.records import IntegrityError

ARCHIVE = find_archive()
POPULATION = find_population_export()
pytestmark = pytest.mark.skipif(ARCHIVE is None, reason="PACER archive checkout not found")


@pytest.fixture(scope="module")
def results():
    return {r.name: r for r in golden.run(ARCHIVE)}


@pytest.mark.parametrize("name, expected", [("precision_d9", 8), ("precision_d13", 8), ("regime", 144)])
def test_every_archived_contrast_reproduces(results, name, expected):
    r = results[name]
    assert r.compared == expected
    assert r.differences == []


def test_headline_ratio_d9():
    """Fig. 2a: deep/typed excess-risk ratio 1.62 (1.49-1.77) under correlated background matching."""
    c = golden.precision_contrasts(load_cohort(ARCHIVE, "precision_d9"), ARCHIVE)["deep vs typed|D0C"]
    assert round(c.ratio, 2) == 1.62 and [round(x, 2) for x in c.ratio_ci] == [1.49, 1.77]
    assert c.deployable


def test_tampered_block_is_rejected(tmp_path):
    copy = tmp_path / "p1_archive"
    shutil.copytree(ARCHIVE, copy, ignore=shutil.ignore_patterns("precision_d13", "regime"))
    path = copy / "precision_d9" / "blocks.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = f.readlines()
    rec = json.loads(lines[0])
    rec["content"] = rec["content"].replace('"shots": 4096', '"shots": 4095', 1)
    lines[0] = json.dumps(rec) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.writelines(lines)
    with pytest.raises(IntegrityError, match="SHA-256"):
        load_cohort(copy, "precision_d9")


def test_count_sweep_saving():
    """Table I / Fig. 2b: typed matches shallow-168 at 118.8 (117.0-133.1) protected ancillas; saving 49 (35-51)."""
    m, _ = golden.count_sweep_result(ARCHIVE.parent / "count_sweep")
    assert round(m.n_star, 1) == 118.8 and [round(x, 1) for x in m.n_star_ci] == [117.0, 133.1]
    assert round(m.saving) == 49 and [round(x) for x in m.saving_ci] == [35, 51]
    assert golden._check_count_sweep(ARCHIVE.parent / "count_sweep").passed


@pytest.mark.skipif(POPULATION is None, reason="population export not found ($BREAKWATER_POPULATION_EXPORT)")
def test_population_d13_reproduces_and_stays_labelled_oracle():
    assert golden._check_population(POPULATION).passed
    effects = golden.population_effects(POPULATION)
    deep_gain = effects["headline"]["R_ex FC - D0C, deep"]
    assert round(100 * effects["R_ex"]["deep|D0C"].point, 3) == 3.234
    assert round(100 * effects["R_ex"]["deep|FC_comp"].point, 3) == 2.431
    assert not deep_gain.deployable  # an observed oracle-decoder improvement, never a deployable gain
    interaction = effects["headline"]["R_ex interaction [(typed-deep)_FC - (typed-deep)_D0C]"]
    assert interaction.ci95[0] < 0 < interaction.ci95[1]  # unresolved at nominal 95%
