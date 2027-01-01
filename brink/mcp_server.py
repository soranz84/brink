"""brink as a Model Context Protocol (MCP) server: the operations of
:mod:`brink.api` as tools an agent can call directly.

    brink mcp            # stdio transport (what agent clients start)

Tools: ``brink_schema``, ``brink_validate``, ``brink_plot_model``,
``brink_run``, and for long analyses ``brink_job_status``, ``brink_job_result``,
``brink_job_cancel``: an analysis runs as a job in a worker process; brink_run
waits at most ``wait_seconds`` and otherwise returns the job id.
``brink_report`` writes the analysis as one HTML file.
``brink_verify`` re-checks a result from its input (brink.verify).  Results are the same JSON-shaped dicts as the command line;
figures come back as PNG images the agent can show the user.  Resources:
``brink://skill`` (how to use brink and report honestly) with its pages
``brink://skill/<page>`` (one feature each) and
``brink://examples/acads_1a`` (an example model).

Needs the package ``mcp`` (installed with brink-slope).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from functools import partial
from importlib import resources
from pathlib import Path

from . import __version__, api

try:       # resolved by FastMCP from this module's globals (postponed annotations)
    from mcp.server.fastmcp import Context
except ImportError:  # pragma: no cover - the mcp extra is optional
    Context = None

INSTRUCTIONS = f"""brink {__version__}: two-dimensional limit-equilibrium slope stability
(Ordinary, Bishop, Janbu corrected, Spencer, GLE, Sarma with non-vertical slices
on a given polyline; circular slip surfaces, and
non-circular ones by block search, path search or particle swarm; weak layers;
anisotropic strength; cohesion varying with depth; distributed and point loads; tension cracks; soil nails,
anchors, geotextiles and piles; pseudo-static seismic kh and kv; rapid drawdown
on circles;
pore pressures from steady or transient finite-element seepage).

How to use it: get the inputs from the user (never invent soil data or geometry);
write a model in brink's input format (call brink_schema first: a short guide
with a complete example); brink_validate it and fix every issue; show the user
brink_plot_model so they can check the geometry, materials and water; then brink_run.
A long analysis (fine grids, refinement, reliability) does not block: brink_run
returns {{"status": "running", "job_id": ...}} after wait_seconds; then call
brink_job_result (it waits again) until the result is there. Do not resubmit the
same model: identical inputs are computed once.

Never state a factor of safety brink did not compute in this session: no hand
estimate and no value remembered from a similar slope, also while inputs are missing.
Report a factor of safety only for methods whose result has "converged": true;
otherwise give the status and message. Pass on every warning (a critical centre on
the edge of the search grid means: extend the grid and run again; a non-circular
search is random: for a design check run it again with another seed). Give the
critical surface, the search settings, brink_version and input.sha256 (and kh if
the model has seismic loading). To check a result someone gives you, call
brink_verify with the result and its model: "reproduced" means brink computes
the same numbers from that input, not that they are right. Never call a
result verified, safe or compliant. brink is a developing engineering tool under
verification; it does not replace qualified engineering judgement or independent
review. The full guidance is the resource brink://skill; special features and
warnings have a page each, e.g. brink://skill/supports or brink://skill/results."""

#: pages of the agent skill (skills/brink/references)
SKILL_PAGES = {
    "results": "checks before reporting a number: every status and warning",
    "format": "input format rules, command line, Python",
    "noncircular": "non-circular surfaces, weak layers, anisotropic strength",
    "loads": "loads, seismic loading, failure direction, tension cracks, cohesion with depth",
    "supports": "soil nails, anchors, geotextiles and piles",
    "water": "rapid drawdown and finite-element seepage",
    "reliability": "reliability and probabilistic sampling",
    "sarma": "Sarma's method with non-vertical slices",
}


def _skill_file(name: str) -> str:
    here = Path(__file__).resolve()
    for p in (here.parent / "skill" / name,                      # installed
              here.parents[1] / "skills" / "brink" / name):      # repository
        if p.exists():
            return p.read_text(encoding="utf-8")
    raise FileNotFoundError("the brink skill is missing from this installation")


def _png(fn) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "fig.png"
        fn(p)
        return p.read_bytes()


def build_server():
    try:
        from mcp.server.fastmcp import Context, FastMCP, Image
        from mcp.types import ToolAnnotations
    except ImportError as e:      # pragma: no cover - depends on the installation
        raise RuntimeError("the MCP server needs the mcp package: pip install mcp") from e
    import anyio

    from .jobs import JobManager
    srv = FastMCP("brink", instructions=INSTRUCTIONS, log_level="WARNING")
    jobs = JobManager()
    srv._brink_jobs = jobs           # for tests and shutdown
    ro = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                         openWorldHint=False)

    @srv.tool(annotations=ro)
    def brink_schema(topic: str = "basic") -> str:
        """brink's input format. Call it without arguments before writing a
        model: a short guide with a complete example, enough for layers, a
        water table and a search for the critical circle. Special features
        have a topic each: circular, noncircular, analysis, materials,
        weak_layers, water, seepage, loads, seismic, tension_crack, supports,
        rapid_drawdown, reliability."""
        try:
            return api.format_guide(topic)
        except ValueError as e:
            return str(e)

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

    async def _answer(model, res, figure):
        out = [json.dumps(res, indent=1, allow_nan=False)]
        if res.get("status") in ("ok", "partial", "failed"):
            out.append(api.tables(model, res))
            if figure:
                out.append(Image(data=await anyio.to_thread.run_sync(
                    lambda: _png(lambda p: api.plot(model, res, p))), format="png"))
        return out

    async def _wait(job_id, wait_seconds, ctx=None):
        """Wait for a job; meanwhile send MCP progress notifications every 10 s
        so that a client that aborts silent calls keeps waiting (the recorded
        sessions were aborted after 1800 s 'without response or progress')."""
        t0 = anyio.current_time()
        last = t0
        while anyio.current_time() - t0 < max(0.0, wait_seconds):
            st = jobs.status(job_id)
            if st["status"] not in ("queued", "running"):
                return st
            now = anyio.current_time()
            if ctx is not None and now - last >= 10.0:
                last = now
                try:
                    await ctx.report_progress(progress=round(now - t0, 1), total=None,
                                              message=f"brink job {job_id} {st['status']}, "
                                                      f"{st['elapsed_s']} s")
                except Exception:  # noqa: BLE001 - progress is best effort
                    pass
            await anyio.sleep(0.5)
        return jobs.status(job_id)

    def _pending(st):
        return [json.dumps({**st, "next": "the analysis is still running; call brink_job_result "
                                          f"with job_id {st['job_id']!r} (it waits up to wait_seconds "
                                          "again) or brink_job_status to check"}, indent=1)]

    @srv.tool(annotations=ro)
    async def brink_run(model: dict | str, figure: bool = True, wait_seconds: float = 240,
                        ctx: Context = None) -> list:
        """Analyse a model. Returns the result JSON (per method: the factor
        of safety only if converged, else null with status and message; the
        critical surface; search statistics; settings; warnings; brink
        version and input hash), the same as Markdown tables to show the user,
        and, if `figure`, a PNG of the result. The analysis runs as a job: if
        it is not finished within `wait_seconds`, this returns
        {"status": "running", "job_id": ...} instead; then call
        brink_job_result. Identical inputs are computed once."""
        st = jobs.submit(model)
        if st.get("status") == "invalid_input":
            return [json.dumps(st, indent=1)]
        st = await _wait(st["job_id"], wait_seconds, ctx)
        if st["status"] == "done":
            return await _answer(model, jobs.result(st["job_id"]), figure)
        if st["status"] in ("queued", "running"):
            return _pending(st)
        return [json.dumps(st, indent=1)]

    @srv.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False,
                                          idempotentHint=True, openWorldHint=False))
    async def brink_report(model: dict | str, path: str, title: str | None = None,
                           wait_seconds: float = 240, ctx: Context = None) -> list:
        """Write the analysis of `model` as one HTML file the user can open in
        a browser or send on: cross-section to zoom, critical surfaces with
        their slices, all warnings, tables, settings, and the model and the
        result for a check with brink verify. `path` is the full path of the
        file, ending in .html; an existing file is replaced only if it is a
        brink report. Call it after brink_run with the same model: the result
        is not computed again. Returns the path, or the job status if the
        analysis is still running (then call it again)."""
        p = Path(path).expanduser()
        if not p.is_absolute():
            return [json.dumps({"status": "invalid_input", "message": "give the full path of the "
                                "report file, e.g. in the user's working folder"}, indent=1)]
        st = jobs.submit(model)
        if st.get("status") == "invalid_input":
            return [json.dumps(st, indent=1)]
        st = await _wait(st["job_id"], wait_seconds, ctx)
        if st["status"] in ("queued", "running"):
            return [json.dumps({**st, "next": "the analysis is still running; call brink_report "
                                              "again with the same model"}, indent=1)]
        if st["status"] != "done":
            return [json.dumps(st, indent=1)]
        res = jobs.result(st["job_id"])
        try:
            out = await anyio.to_thread.run_sync(lambda: api.report(model, res, p, title))
        except (ValueError, OSError) as e:
            return [json.dumps({"status": "not_written", "message": str(e)}, indent=1)]
        return [json.dumps({"status": "written", "path": out, "analysis_status": res["status"]},
                           indent=1)]

    @srv.tool(annotations=ro)
    async def brink_verify(result: dict | str, model: dict | str, surfaces_only: bool = False,
                           wait_seconds: float = 240, ctx: Context = None) -> list:
        """Re-check a brink result from its input: is `model` the input the
        result records (SHA-256), does every method give the recorded factor
        of safety on its recorded critical surface, and (unless
        `surfaces_only`) does the whole analysis run again give the same
        results, surfaces, reliability and settings? `result` is the result
        JSON (object or text). Returns a report with status "reproduced",
        "not_reproduced", "input_mismatch" or "invalid_result". It checks
        provenance and determinism, not whether the method is right. Runs as
        a job like brink_run (never answered from the cache); if not finished
        within `wait_seconds`, call brink_job_result with the job id."""
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except ValueError as e:
                return [json.dumps({"brink_version": __version__, "status": "invalid_result",
                                    "message": f"result is not JSON: {e}"}, indent=1)]
        st = jobs.submit_verify(result, model, surfaces_only)
        if st.get("status") == "invalid_input":
            return [json.dumps(st, indent=1)]
        st = await _wait(st["job_id"], wait_seconds, ctx)
        if st["status"] == "done":
            return [json.dumps(jobs.result(st["job_id"]), indent=1, allow_nan=False)]
        if st["status"] in ("queued", "running"):
            return _pending(st)
        return [json.dumps(st, indent=1)]

    @srv.tool(annotations=ro)
    async def brink_job_status(job_id: str) -> dict:
        """State of an analysis job: queued, running, done, failed or
        cancelled, with the elapsed time and, while running, the expected
        size of the analysis."""
        return jobs.status(job_id)

    @srv.tool(annotations=ro)
    async def brink_job_result(job_id: str, model: dict | str | None = None, figure: bool = True,
                               wait_seconds: float = 240, ctx: Context = None) -> list:
        """Result of an analysis job, waiting up to `wait_seconds`. Pass the
        same `model` to also get the tables and the figure; without it only
        the result JSON is returned. Returns the job status if it is still
        running."""
        st = await _wait(job_id, wait_seconds, ctx)
        if st["status"] != "done":
            return _pending(st) if st["status"] in ("queued", "running") else [json.dumps(st, indent=1)]
        res = jobs.result(job_id)
        if model is None:
            return [json.dumps(res, indent=1, allow_nan=False)]
        return await _answer(model, res, figure)

    @srv.tool(annotations=ro)
    async def brink_job_cancel(job_id: str) -> dict:
        """Cancel a queued job. A job that is already running finishes; its
        result can be ignored."""
        return jobs.cancel(job_id)

    @srv.resource("brink://skill", mime_type="text/markdown")
    def skill() -> str:
        """How to use brink and report its results honestly."""
        return _skill_file("SKILL.md")

    for page, about in SKILL_PAGES.items():
        srv.resource(f"brink://skill/{page}", name=f"skill_{page}", description=about,
                     mime_type="text/markdown")(partial(_skill_file, f"references/{page}.md"))

    @srv.resource("brink://examples/acads_1a", mime_type="application/yaml")
    def example() -> str:
        """ACADS 1(a) (Slide2 Verification Problem #1) in brink's input format."""
        return resources.files("brink").joinpath("examples/acads_1a.yaml").read_text(encoding="utf-8")

    @srv.resource("brink://examples/acads_1a_noncircular", mime_type="application/yaml")
    def example_noncircular() -> str:
        """ACADS 1(a) with a non-circular path search (format 0.3)."""
        return resources.files("brink").joinpath("examples/acads_1a_noncircular.yaml").read_text(
            encoding="utf-8")

    @srv.resource("brink://examples/seepage_slope", mime_type="application/yaml")
    def example_seepage() -> str:
        """A slope with pore pressures from steady finite-element seepage
        (format 0.5; illustrative, needs rift)."""
        return resources.files("brink").joinpath("examples/seepage_slope.yaml").read_text(
            encoding="utf-8")

    @srv.resource("brink://examples/transient_seepage_slope", mime_type="application/yaml")
    def example_transient_seepage() -> str:
        """A slope with pore pressures from transient finite-element seepage,
        10 days after a rise of the water level (format 0.6; illustrative,
        needs rift)."""
        return resources.files("brink").joinpath(
            "examples/transient_seepage_slope.yaml").read_text(encoding="utf-8")

    return srv


def _private_stdin() -> None:
    """Keep the protocol's input channel out of the worker processes.  On
    Windows a worker that inherits it hangs while Python starts, because the
    server is waiting for the next message on the same pipe: an analysis then
    ran only when the client happened to send something.  The server reads a
    private copy; file descriptor 0, which the workers inherit, is empty."""
    private = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    sys.stdin = io.TextIOWrapper(os.fdopen(private, "rb"), encoding="utf-8")


def main() -> None:
    srv = build_server()
    _private_stdin()
    srv.run("stdio")


if __name__ == "__main__":
    main()
