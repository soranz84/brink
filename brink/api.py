"""brink as a library for agents and programs: the same operations and the
same JSON-shaped answers as the command line, without files or processes.

    import brink.api as b
    report = b.validate(model)            # {"status": "valid"|"invalid_input", ...}
    result = b.run(model)                 # the result dict of `brink run`
    b.plot(model, result, "result.png")   # figure of the model (and result)

``model`` is a dict (as parsed from YAML or JSON), a path to a YAML/JSON
file, or YAML text.  No function raises on invalid input: ``validate`` and
``run`` return ``{"status": "invalid_input", "issues": [...]}`` instead, so
the caller always gets a structured answer.
"""
from __future__ import annotations

from pathlib import Path

from . import __version__
from .model import Model, ModelError, load, schema as _schema


def _load(model) -> Model:
    if isinstance(model, Model):
        return model
    if isinstance(model, str) and "\n" in model and not Path(model).exists():
        import yaml
        try:
            model = yaml.safe_load(model)
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            from .model import Issue
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
            raise ModelError([Issue("", f"not valid YAML{where}: {getattr(e, 'problem', e)}",
                                    "fix the YAML syntax (indentation, colons, brackets)")])
        if not isinstance(model, dict):
            from .model import Issue
            raise ModelError([Issue("", "the text does not contain a mapping of keys",
                                    "start from an example in examples/ or brink.api.schema()")])
    return load(model)


def _invalid(e: ModelError) -> dict:
    return {"brink_version": __version__, "status": "invalid_input",
            "issues": [i.as_dict() for i in e.issues]}


def schema() -> dict:
    """The JSON Schema of the input format."""
    return _schema()


def validate(model) -> dict:
    try:
        m = _load(model)
    except ModelError as e:
        return _invalid(e)
    return {"brink_version": __version__, "status": "valid",
            "input": {"file": m.source, "sha256": m.sha256}, "warnings": m.warnings}


def run(model) -> dict:
    """Analyse; returns the result dict (see brink.analysis.run)."""
    from .analysis import run as _run
    try:
        m = _load(model)
    except ModelError as e:
        return _invalid(e)
    return _run(m)


def plot(model, result: dict | None = None, path="brink.png", title: str | None = None) -> str:
    """Write a figure: the model alone, or with ``result`` its critical
    surfaces and factors of safety.  Returns the path written."""
    from .plot import model_figure, result_figure
    m = _load(model)
    if result is None or result.get("status") == "invalid_input":
        return model_figure(m, path, title)
    return result_figure(m, result, path, title)
