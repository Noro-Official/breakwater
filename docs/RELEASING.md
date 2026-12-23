# Releasing Breakwater

How a version goes from this repository to `pip install breakwater-qec`, a public repository, a documentation
site and a citable DOI. Steps marked **owner** are decisions or account actions only the owner can take;
nothing in this repository takes them automatically.

## 0. Before the first public release

1. Merge the release branch into `main` with the audit items that block release closed or explicitly deferred
   in `docs/AUDIT.md`.
2. Full test suite with Stim and PyMatching installed: `pip install -e ".[test,all]" && pytest -q`.
3. Build and check the package: `python -m build && twine check dist/*`, then install the wheel in a fresh
   virtual environment and run `examples/00_quickstart.py` and `examples/colab_quickstart.ipynb`.
4. Documentation builds: `pip install -e ".[docs]" && mkdocs build --strict`.

## 1. Public repository (owner)

This repository's history contains unpublished research results and developer-machine paths, so the public
repository starts from a clean snapshot rather than by making this one public.

    python scripts/export_public.py ../breakwater-public

The script copies the tracked files minus `scripts/public_exclude.txt`, runs `scripts/check_public.py` and
makes a single commit. Review the snapshot, then create the public repository on GitHub and push it. The
package metadata, README badges and docs assume the public repository is `Noro-Official/breakwater`; if the
private repository keeps that name, rename the private one first (for example to `breakwater-private`) or
change the URLs in `pyproject.toml`, `README.md`, `mkdocs.yml` and `docs/index.md`.

Later releases: export again and copy the changes over, or keep developing in the public repository and
leave research-only material in the private one.

## 2. PyPI (owner)

1. Create the project on pypi.org and test.pypi.org with trusted publishing: owner `Noro-Official`, repository
   the public one, workflow `release.yml`, environments `pypi` and `testpypi`.
2. Dry run: Actions → release → Run workflow → `testpypi`. Then in a fresh environment
   `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "breakwater-qec[open]"`.
3. Release: `git tag v0.12.0 && git push origin v0.12.0`. A PyPI version can never be re-uploaded, only
   yanked, so the tag must point at the commit that passed the dry run.

`breakwater-pacer` (the research commands, `packages/breakwater-pacer`) is a separate distribution. **Owner:** to
publish it, register it as its own trusted publisher on pypi.org. Until then it installs from the repository.

HAL is not on PyPI, and PyPI refuses direct-URL dependencies, so the HAL-RISE adapter's dependency is installed
by hand (see `examples/hal_rise/README.md`).

## 3. Software DOI on Zenodo (owner)

1. Sign in to zenodo.org with GitHub, open Settings → GitHub, and switch on the public repository.
2. Publish a GitHub release for the tag. Zenodo archives it and mints a version DOI and a concept DOI, using
   `.zenodo.json` for the metadata.
3. Add the concept DOI to `CITATION.cff` (`doi:`) and the README badge. A minted DOI cannot be deleted.

## 4. Documentation site

`.github/workflows/docs.yml` builds the MkDocs site on every push to `main` that touches the docs and deploys
it to GitHub Pages. **Owner:** in the public repository, Settings → Pages → Source: GitHub Actions. Actions
minutes are free for public repositories.

## Active users

Downloads, clones and stars count machines and attention, not users. Breakwater counts an **active user** as
a person outside the project who, in the last 30 days, did at least one of:

- opened an issue, discussion or pull request about their own use;
- submitted a benchmark run or shared a result, notebook or figure made with Breakwater;
- told us directly (email or a call) that they ran it on their own circuit, layout, decoder or data;
- cited it or depends on it in public code.

Keep the list by hand in a private file (name, group, date, what they ran, link). `scripts/adoption_metrics.py`
records the supporting counters daily: PyPI downloads, GitHub views, unique cloners, referrers, and outside
issue and pull-request authors.
