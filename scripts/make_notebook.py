"""Build examples/00_quickstart.ipynb from examples/00_quickstart.py ('# %%' cells). Run after editing the
script; tests/test_quickstart.py fails if the two differ."""

import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "examples" / "00_quickstart.py"


def notebook(text: str) -> dict:
    cells = []
    for block in text.split("# %%")[1:]:
        head, _, body = block.partition("\n")
        if head.strip() == "[markdown]":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.strip("\n").split("\n")]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})
        else:
            cells.append(
                {
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                    "source": body.strip("\n"),
                }
            )
    return {
        "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(text: str) -> str:
    return json.dumps(notebook(text), indent=1) + "\n"


if __name__ == "__main__":
    out = SRC.with_suffix(".ipynb")
    out.write_text(render(SRC.read_text()))
    print(f"wrote {out}")
    sys.exit(0)
