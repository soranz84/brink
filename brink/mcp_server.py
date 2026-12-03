"""brink as a Model Context Protocol (MCP) server: the operations of
:mod:`brink.api` as tools an agent can call directly.

    brink mcp            # stdio transport (what agent clients start)

Tools: ``brink_schema``, ``brink_validate``, ``brink_plot_model``,
``brink_run``.  Results are the same JSON-shaped dicts as the command line;
figures come back as PNG images the agent can show the user.  Resources:
``brink://skill`` (how to use brink and report honestly) and
``brink://examples/acads_1a`` (an example model).

Requires the optional dependency ``mcp`` (``pip install brink-slope[mcp]``).
"""
from __future__ import annotations

import json
import tempfile
from importlib import resources
from pathlib import Path

from . import __version__, api

INSTRUCTIONS = f"""brink {__version__}: two-dimensional limit-equilibrium slope stability
(Ordinary, Bishop, Janbu corrected, Spencer, GLE; circular slip surfaces).

How to use it: get the inputs from the user (never invent soil data or geometry);
write a model in brink's input format (brink_schema; example: resource
brink://examples/acads_1a); brink_validate it and fix every issue; show the user
brink_plot_model so they can check the geometry, materials and water; then brink_run.

Report a factor of safety only for methods whose result has "converged": true;
otherwise give the status and message. Pass on every warning (a critical centre on
the edge of the search grid means: extend the grid and run again). Give the
critical surface, the search settings, brink_version and input.sha256. Never call a
result verified, safe or compliant. brink is a developing engineering tool under
verification; it does not replace qualified engineering judgement or independent
review. The full guidance is the resource brink://skill."""


def _png(fn) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "fig.png"
        fn(p)
        return p.read_bytes()


def build_server():
    try:
        from mcp.server.fastmcp import FastMCP, Image
        from mcp.types import ToolAnnotations
    except ImportError as e:      # pragma: no cover - depends on the installation
        raise RuntimeError("the MCP server needs the mcp package: pip install brink-slope[mcp]") from e
    import anyio

    srv = FastMCP("brink", instructions=INSTRUCTIONS, log_level="WARNING")
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                         openWorldHint=False)

    @srv.tool(annotations=ro)
    def brink_schema() -> dict:
        """The JSON Schema of brink's input format (version 0.1): every key,
        its unit, allowed values and default."""
        return api.schema()

    @srv.tool(annotations=ro)
    def brink_validate(model: dict | str) -> dict:
        """Check a model without analysing it. `model` is the model as an
        object, or as YAML/JSON text. Returns status "valid", or
        "invalid_input" with every issue (path, message, hint)."""
        return api.validate(model)

    @srv.tool(annotations=ro)
    async def brink_plot_model(model: dict | str) -> list:
        """Figure of the model (material regions with their properties,
        ground surface, water table, search grid) as a PNG image, to show the
        user before running. Returns the validation report instead if the
        model is invalid."""
        rep = api.validate(model)
        if rep["status"] != "valid":
            return [json.dumps(rep, indent=1)]
        data = await anyio.to_thread.run_sync(lambda: _png(lambda p: api.plot(model, None, p)))
        return [Image(data=data, format="png")]

    @srv.tool(annotations=ro)
    async def brink_run(model: dict | str, figure: bool = True) -> list:
        """Analyse a model. Returns the result JSON (per method: the factor
        of safety only if converged, else null with status and message; the
        critical surface; search statistics; settings; warnings; brink
        version and input hash), the same as Markdown tables to show the user, and, if
        `figure`, a PNG of the result. A grid
        search of a few thousand circles takes from seconds to minutes."""
        res = await anyio.to_thread.run_sync(lambda: api.run(model))
        out = [json.dumps(res, indent=1, allow_nan=False)]
        if res.get("status") in ("ok", "partial", "failed"):
            out.append(api.tables(model, res))
        if figure and res.get("status") in ("ok", "partial", "failed"):
            out.append(Image(data=await anyio.to_thread.run_sync(
                lambda: _png(lambda p: api.plot(model, res, p))), format="png"))
        return out

    @srv.resource("brink://skill", mime_type="text/markdown")
    def skill() -> str:
        """How to use brink and report its results honestly."""
        p = Path(__file__).resolve().parents[1] / "skills" / "brink" / "SKILL.md"
        return p.read_text(encoding="utf-8") if p.exists() else INSTRUCTIONS

    @srv.resource("brink://examples/acads_1a", mime_type="application/yaml")
    def example() -> str:
        """ACADS 1(a) (Slide2 Verification Problem #1) in brink's input format."""
        return resources.files("brink").joinpath("examples/acads_1a.yaml").read_text(encoding="utf-8")

    return srv


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
