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
    with pytest.raises(SystemExit) as e:
        cli.main(["research", "--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("verify", "anchor", "report", "m3", "status", "ingest"):
        assert cmd in out
