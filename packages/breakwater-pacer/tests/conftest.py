"""These tests need breakwater-pacer itself, which a core-only development install does not have."""

from importlib.util import find_spec

collect_ignore_glob = [] if find_spec("breakwater_pacer") else ["test_*.py"]
