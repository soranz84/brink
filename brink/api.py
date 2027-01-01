"""brink as a library for agents and programs: the same operations and the
same JSON-shaped answers as the command line, without files or processes.

    import brink.api as b
    report = b.validate(model)            # {"status": "valid"|"invalid_input", ...}
    result = b.run(model)                 # the result dict of `brink run`
    b.verify(result, model)               # re-check a result from its input
    b.plot(model, result, "result.png")   # figure of the model (and result)
    print(b.tables(model, result))        # Markdown tables of the result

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
    # YAML/JSON text contains a line break; a path does not.  (Until 3 Dec
    # 2026 Path(text).exists() was asked first, which raises "File name too
    # long" on Linux for model text.)
    if isinstance(model, str) and "\n" in model:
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


def format_guide(topic: str = "basic") -> str:
    """The input format as text for an agent: a short guide with a complete
    model, or one topic of it (brink.guide.TOPICS)."""
    from .guide import format_guide as _guide
    return _guide(topic)


def validate(model) -> dict:
    try:
        m = _load(model)
    except ModelError as e:
        return _invalid(e)
    return {"brink_version": __version__, "status": "valid",
            "input": {"file": m.source, "sha256": m.sha256}, "warnings": m.warnings}


def run(model, processes: int | None = 1) -> dict:
    """Analyse; returns the result dict (see brink.analysis.run, also for
    ``processes``)."""
    from .analysis import run as _run
    try:
        m = _load(model)
    except ModelError as e:
        return _invalid(e)
    return _run(m, processes=processes)


def verify(result: dict, model, surfaces_only: bool = False, processes: int | None = 1) -> dict:
    """Re-check ``result`` against ``model`` (brink.verify): status
    "reproduced", "not_reproduced", "input_mismatch", "invalid_result" or
    "invalid_input", with every comparison."""
    from .verify import verify as _verify
    return _verify(result, model, surfaces_only=surfaces_only, processes=processes)


def tables(model, result: dict) -> str:
    """Markdown tables of a result: materials, methods, nails, reliability,
    warnings (brink.tables)."""
    from .tables import markdown
    return markdown(_load(model), result)


def report(model, result: dict, path="brink-report.html", title: str | None = None) -> str:
    """Write the analysis as one HTML file to open in a browser or to send on:
    zoomable cross-section, all warnings, tables, settings, and the model and
    the result themselves (brink.report).  Returns the path written."""
    from .report import write
    return write(_load(model), result, path, title)


def plot(model, result: dict | None = None, path="brink.png", title: str | None = None) -> str:
    """Write a figure: the model alone, or with ``result`` its critical
    surfaces and factors of safety.  Returns the path written."""
    from .plot import model_figure, result_figure
    m = _load(model)
    if result is None or result.get("status") == "invalid_input":
        return model_figure(m, path, title)
    return result_figure(m, result, path, title)
