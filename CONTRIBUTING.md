# Contributing to Breakwater

Thanks for looking. Breakwater is research software for PACER; contributions that make it more correct,
more general or easier to use are welcome.

## Setting up

```
git clone https://github.com/Noro-Official/breakwater
cd breakwater
pip install -e ".[dev]" -e packages/breakwater-pacer   # the second is only needed for PACER research code
pre-commit install          # runs ruff lint and format on every commit
pytest
```

The `[open]` extra (Stim and PyMatching) covers the open model, the burst tools, the benchmark and HAL-RISE.
Some modules (`regenerate`, `chain_campaign`, `campaigns`, `archive`, `golden`) drive PACER's own simulator,
which is not public; their tests skip without it.

## What a change needs

- A test that fails without the change. For statistics or physics, a test against a known answer (a brute
  force, a closed form or an injected truth), not only against the code's own earlier output.
- Frozen protocols (`packages/breakwater-pacer/src/breakwater_pacer/protocols/*.json`) are never edited. A change of plan is a new
  protocol file or an amendment recorded inside it, with the reason.
- Results pages in `docs/results/` are generated (`breakwater research ingest`, `breakwater research anchor`, `breakwater
  report`). Change the generator, not the page; CI checks they are current.
- Oracle decoders (those told the realised event) are never reported as deployable; register any new
  decoder in `information.py` with its information set.
- `python scripts/check_public.py` passes (no credentials, keys or machine paths).

## Benchmark submissions

To enter a decoder that must cope with unannounced bursts, use the [leaderboard](leaderboard/README.md). You send
predictions, not code. The layout benchmark below asks a different question.

See [docs/BENCHMARK.md](docs/BENCHMARK.md). Open a pull request adding your run folder under
`benchmarks/submissions/<name>/` with its `bench.json` and the file defining your policy or decoder;
`breakwater bench validate` must pass on it.

## Style

Code is formatted and linted with ruff (`ruff format . && ruff check .`; CI enforces both).

Plain, specific prose in docs and docstrings: say what a function returns and why, with units. Line length
110.
