import pytest

from breakwater_qec import cli


def test_research_commands_are_grouped_and_old_names_still_work(capsys):
    pytest.importorskip("breakwater_pacer")
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    top = capsys.readouterr().out
    assert "research" in top
    assert "regenerate" not in top and "verify" not in top.split("options:")[0].split("command\n", 1)[-1]
    for name in ("verify", "report"):
        with pytest.raises(SystemExit):
            cli.main([name, "--help"])
        assert f"breakwater research {name}" in capsys.readouterr().out
        with pytest.raises(SystemExit):
            cli.main(["research", name, "--help"])
        assert f"breakwater research {name}" in capsys.readouterr().out
