"""brink command line, designed to be driven by an agent.

    brink validate MODEL.yaml                 check a model; JSON report on stdout
    brink run MODEL.yaml [-o OUT.json] [--figure OUT.png] [--tables OUT.md]
                                              analyse; JSON result on stdout or to OUT
    brink plot MODEL.yaml -o OUT.png          figure of the model (input)
    brink verify RESULT.json MODEL.yaml [--surfaces-only] [-o OUT.json]
                                              re-check a result from its input
    brink schema [TOPIC]                      print the input JSON Schema (long); TOPIC "basic":
                                              a short guide, others: one feature
    brink mcp                                 serve the tools over MCP (stdio)

MODEL may be ``-``: the model (YAML or JSON) is read from stdin.

Every command writes JSON.  Exit codes: 0 success (``run``: every requested
method converged; ``verify``: reproduced), 1 invalid input, 2 analysis done
but some method did not converge (``status`` "partial" or "failed"), 3
internal error, 4 ``verify``: not reproduced, or the model is not the
result's input.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from . import __version__


def _dump(obj, out=None) -> None:
    text = json.dumps(obj, indent=2, allow_nan=False)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")


def _invalid(e) -> int:
    _dump({"brink_version": __version__, "status": "invalid_input",
           "issues": [i.as_dict() for i in e.issues]})
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="brink", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"brink {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check a model file")
    v.add_argument("model", help="model file, or - for stdin")
    r = sub.add_parser("run", help="analyse a model file")
    r.add_argument("model", help="model file, or - for stdin")
    r.add_argument("-o", "--output", help="write the result JSON here instead of stdout")
    r.add_argument("--figure", help="also write a figure of the result (png, pdf, svg)")
    r.add_argument("--report", help="also write a report as one HTML file, to open in a browser "
                   "or send on (.html)")
    r.add_argument("--tables", help="also write Markdown tables of the result (.md)")
    r.add_argument("--lambda-figure", help="also write the F-lambda equilibrium curves of the "
                                           "Spencer/GLE results (png, pdf, svg)")
    p = sub.add_parser("plot", help="figure of the model")
    p.add_argument("model", help="model file, or - for stdin")
    p.add_argument("-o", "--output", required=True, help="figure file (png, pdf, svg)")
    vf = sub.add_parser("verify", help="re-check a result: same input, same numbers?")
    vf.add_argument("result", help="result JSON written by brink run")
    vf.add_argument("model", help="the model file the result was computed from")
    vf.add_argument("--surfaces-only", action="store_true",
                    help="only re-solve the recorded critical surfaces (fast); do not repeat "
                         "the search")
    vf.add_argument("-o", "--output", help="write the report JSON here instead of stdout")
    sc = sub.add_parser("schema", help="print the input format")
    sc.add_argument("topic", nargs="?", default="json",
                    help="basic: short guide with a complete model (start here); a feature, e.g. "
                         "supports; without a topic: the whole JSON Schema")
    sub.add_parser("mcp", help="run the MCP server on stdio (for agent clients)")
    args = ap.parse_args(argv)
    if args.cmd == "mcp":
        from .mcp_server import main as mcp_main
        mcp_main()
        return 0
    if args.cmd == "verify":
        try:
            try:
                result = json.loads(Path(args.result).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                _dump({"brink_version": __version__, "status": "invalid_result",
                       "message": f"cannot read the result JSON: {e}"})
                return 1
            from .verify import verify
            rep = verify(result, args.model, surfaces_only=args.surfaces_only, processes=None)
            _dump(rep, args.output)
            if args.output:
                _dump({"status": rep["status"], "output": str(args.output)})
            return {"reproduced": 0, "invalid_result": 1, "invalid_input": 1}.get(rep["status"], 4)
        except Exception as e:  # noqa: BLE001 - reported, never hidden
            _dump({"brink_version": __version__, "status": "internal_error",
                   "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
            return 3

    from .model import ModelError, load, schema
    try:
        if args.cmd == "schema":
            if args.topic == "json":
                _dump(schema())
                return 0
            from .guide import format_guide
            try:
                text = format_guide(args.topic)
            except ValueError as e:
                _dump({"brink_version": __version__, "status": "invalid_input",
                       "issues": [{"path": "", "message": str(e), "hint": "brink schema basic"}]})
                return 1
            if hasattr(sys.stdout, "reconfigure"):     # the Windows default lacks some characters
                sys.stdout.reconfigure(encoding="utf-8")
            sys.stdout.write(text + "\n")
            return 0
        try:
            if args.model == "-":
                from .api import _load
                m = _load(sys.stdin.read() + "\n")
            else:
                m = load(args.model)
        except ModelError as e:
            return _invalid(e)
        if args.cmd == "plot":
            from .plot import model_figure
            _dump({"status": "ok", "figure": model_figure(m, args.output)})
            return 0
        if args.cmd == "validate":
            _dump({"brink_version": __version__, "status": "valid", "input": {
                "file": m.source, "sha256": m.sha256}, "warnings": m.warnings})
            return 0
        from .analysis import run
        res = run(m, processes=None)
        if args.tables:
            from .tables import markdown
            Path(args.tables).write_text(markdown(m, res), encoding="utf-8")
            res["tables"] = args.tables
        if args.figure:
            from .plot import result_figure
            res["figure"] = result_figure(m, res, args.figure)
        if args.report:
            from .report import write
            res["report"] = write(m, res, args.report)
        if args.lambda_figure:
            from .plot import equilibrium_figure
            # None when no Spencer/GLE result carries the curves
            res["lambda_figure"] = equilibrium_figure(res, args.lambda_figure)
        _dump(res, args.output)
        if args.output:
            _dump({"status": res["status"], "output": str(args.output),
                   **({"figure": res["figure"]} if args.figure else {}),
                   **({"report": res["report"]} if args.report else {}),
                   **({"lambda_figure": res["lambda_figure"]} if args.lambda_figure else {}),
                   **({"tables": res["tables"]} if args.tables else {})})
        return 0 if res["status"] == "ok" else 2
    except Exception as e:  # noqa: BLE001 - reported, never hidden
        _dump({"brink_version": __version__, "status": "internal_error",
               "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
        return 3


if __name__ == "__main__":
    sys.exit(main())
