def test_cli_builds_and_lists_commands(capsys):
    """Every subcommand registers without clashing (a duplicate name breaks the whole CLI)."""
    import pytest

    from breakwater_qec import cli

    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("research", "check", "certify", "bench", "fit-bursts", "presets"):
        assert cmd in out
    pytest.importorskip("breakwater_pacer")
    with pytest.raises(SystemExit) as e:
        cli.main(["research", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("verify", "anchor", "report", "m3", "status", "ingest"):
        assert cmd in out


def test_research_commands_say_what_to_install_when_the_package_is_missing(capsys, monkeypatch):
    from breakwater_qec import cli

    monkeypatch.setattr(cli, "_pacer_installed", lambda: False)
    assert cli.main(["research", "verify"]) == 2 and cli.main(["verify", "--show", "3"]) == 2
    assert "breakwater-pacer" in capsys.readouterr().err
