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
verification/
  run_vp01.py        reproduces Slide Verification Problem #1 end-to-end
  run_vp02.py        reproduces Slide Verification Problem #2 (tension crack)
  run_vp03.py        reproduces Slide Verification Problem #3 (three layers)
  make_figures_vp01.py / _vp02.py / _vp03.py
tests/               pytest suite (identities + published-value checks)
report/              LaTeX report of the verification study
results/             machine-readable results (JSON) used by the report
```

## Name

brink was called SlideVibes until 3 December 2026. The Python package is `brink`,
the distribution on PyPI `brink-slope`.
