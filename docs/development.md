# Development

[README](https://github.com/soranz84/brink/blob/main/README.md) · [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md) · [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md) · [Verification](https://github.com/soranz84/brink/blob/main/docs/verification.md) · [Development](https://github.com/soranz84/brink/blob/main/docs/development.md)

## Set-up

To work on brink itself, clone the repository and run:

```bash
pip install -e .[dev]
python -m pytest tests/ -q
python verification/run_vp01.py        # ~20 s grid + a few minutes of Spencer/GLE
```

## What is here

```
brink/           the package
  geometry.py        ground surface, materials, circular trial surfaces
  lem.py             Fellenius, Bishop simplified, Morgenstern-Price (Spencer / GLE)
  gridsearch.py      Slide-style centre-grid + radius search for the critical circle
  model.py           YAML input: loading and validation (schema/model.schema.json)
  analysis.py        runs a model; results with status, settings, warnings, hash
  cli.py             `brink validate | run | plot | verify | schema | mcp`
  verify.py          re-checks a result from the input it records
  examples/          models in brink's input format (our own re-encodings)
skills/brink/        the agent skill: SKILL.md (core) and references/ (one page per feature)
.claude-plugin/      Claude Code plugin and its marketplace; the version is that of brink
llms.txt             entry page for agents that read the web
verification/
  run_vp01.py        reproduces Slide Verification Problem #1 end-to-end
  run_vp02.py        reproduces Slide Verification Problem #2 (tension crack)
  run_vp03.py        reproduces Slide Verification Problem #3 (three layers)
  make_figures_vp01.py / _vp02.py / _vp03.py
tests/               pytest suite (identities + published-value checks)
report/              LaTeX report of the verification study
results/             machine-readable results (JSON) used by the report
```

## Version number

A release changes the version in `pyproject.toml`, `brink/__init__.py`,
`server.json` (twice), `.claude-plugin/plugin.json` (twice) and `CITATION.cff`.
`tests/test_packaging.py` compares all but the last. The plugin asks
PyPI for exactly its version and new plugin users get what is on `main`. So release
from a branch and update `main` when the version is on PyPI.

## Name

brink was called SlideVibes until 3 December 2026. The Python package is `brink`,
the distribution on PyPI `brink-slope`.

## Website

The website is in `website/`. `make_data.py` lets brink compute the slope on the
start page, the example reports and the verification chart. `build.py` writes the
site to `website/_site`, with the pages in `docs/` as documentation:

```bash
python website/make_data.py                              # only if the numbers could change
uv run --with markdown python website/build.py
```

Open `website/_site/index.html` to see it. The site loads nothing from other servers.
The `website` workflow builds and publishes it at <https://soranz84.github.io/brink/>
when one of its sources changes on `main`.
