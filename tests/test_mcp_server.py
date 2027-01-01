"""brink's MCP server, driven by an MCP client session in memory: the tools
list, validation, a run on the ACADS 1(a) critical circle with its figure,
and the resources."""
import json
import sys
from pathlib import Path

import pytest
import yaml

mcp = pytest.importorskip("mcp")
pytest.importorskip("matplotlib")
import anyio  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from brink.mcp_server import build_server  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "brink" / "examples" / "acads_1a.yaml"


def _model():
    d = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    d["analysis"]["surface"] = {"type": "circle", "center": [29.104, 55.527], "radius": 30.527}
    d["analysis"]["methods"] = ["bishop", "spencer"]
    return d


def test_mcp_tools_end_to_end(tmp_path):
    async def go():
        srv = build_server()
        async with create_connected_server_and_client_session(srv._mcp_server) as s:
            tools = {t.name: t for t in (await s.list_tools()).tools}
            assert set(tools) == {"brink_report", "brink_schema", "brink_validate", "brink_plot_model", "brink_run",
                                  "brink_verify", "brink_job_status", "brink_job_result",
                                  "brink_job_cancel"}
            assert tools["brink_run"].annotations.readOnlyHint

            r = await s.call_tool("brink_validate", {"model": {"brink": "0.1"}})
            rep = json.loads(r.content[0].text)
            assert rep["status"] == "invalid_input" and rep["issues"]

            r = await s.call_tool("brink_run", {"model": _model()})
            assert not r.isError
            res = json.loads(r.content[0].text)
            assert res["status"] == "ok"
            assert res["results"]["bishop"]["factor_of_safety"] == pytest.approx(0.987, abs=5e-3)
            # result JSON, Markdown tables, figure
            assert r.content[1].type == "text" and "### Results" in r.content[1].text
            assert r.content[2].type == "image" and r.content[2].mimeType == "image/png"

            # the same analysis as an HTML file
            out = tmp_path / "report.html"
            v = await s.call_tool("brink_report", {"model": _model(), "path": str(out)})
            assert json.loads(v.content[0].text)["status"] == "written"
            assert res["input"]["sha256"] in out.read_text(encoding="utf-8")
            v = await s.call_tool("brink_report", {"model": _model(), "path": "report.html"})
            assert json.loads(v.content[0].text)["status"] == "invalid_input"

            # verify that result (as text), computed again, not from the cache
            v = await s.call_tool("brink_verify", {"result": r.content[0].text, "model": _model()})
            rep = json.loads(v.content[0].text)
            assert rep["status"] == "reproduced" and rep["rerun"]["done"]
            bad = dict(res, results={**res["results"], "bishop": {
                **res["results"]["bishop"], "factor_of_safety": 1.2}})
            v = await s.call_tool("brink_verify", {"result": bad, "model": _model(),
                                                   "surfaces_only": True})
            assert json.loads(v.content[0].text)["status"] == "not_reproduced"

            r = await s.call_tool("brink_plot_model", {"model": yaml.safe_dump(_model())})
            assert r.content[0].type == "image"

            sk = await s.read_resource("brink://skill")
            assert "converged" in sk.contents[0].text
            pages = {str(x.uri) for x in (await s.list_resources()).resources}
            for p in (Path(__file__).resolve().parents[1] / "skills" / "brink" / "references").glob("*.md"):
                assert f"brink://skill/{p.stem}" in pages
                sk = await s.read_resource(f"brink://skill/{p.stem}")
                assert sk.contents[0].text == p.read_text(encoding="utf-8")
            ex = await s.read_resource("brink://examples/acads_1a")
            assert "ACADS" in ex.contents[0].text

    anyio.run(go)


def test_analysis_finishes_while_the_client_is_silent():
    """The real command over stdio.  On Windows the worker process used to
    hang on the server's stdin until the client sent another message; on Linux
    a forked worker never started."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        server = StdioServerParameters(command=sys.executable, args=["-m", "brink", "mcp"],
                                       cwd=str(EXAMPLE.parents[2]))
        async with stdio_client(server) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                ans = await s.call_tool("brink_run", {"model": _model(), "figure": False,
                                                      "wait_seconds": 200})
                return json.loads(ans.content[0].text)

    res = anyio.run(go)
    assert res["status"] == "ok", res
    assert res["results"]["bishop"]["converged"]
