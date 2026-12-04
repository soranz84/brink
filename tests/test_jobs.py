"""Analyses as jobs (brink.jobs) and the MCP tools that use them: an agent's
tool call never waits longer than it chooses (found necessary in the recorded
B2 sessions, where reliability runs exceeded the client's 30-minute limit)."""
import json
import time
from pathlib import Path

import pytest
import yaml

from brink import api
from brink.jobs import JobManager, estimate

EX = Path(__file__).resolve().parents[1] / "brink" / "examples" / "acads_1a.yaml"


def _circle_model():
    d = yaml.safe_load(EX.read_text(encoding="utf-8"))
    d["analysis"]["surface"] = {"type": "circle", "center": [29.104, 55.527], "radius": 30.527}
    d["analysis"]["methods"] = ["bishop"]
    return d


def _wait_done(jobs, jid, limit=120.0):
    t0 = time.time()
    while time.time() - t0 < limit:
        st = jobs.status(jid)
        if st["status"] not in ("queued", "running"):
            return st
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def test_job_lifecycle_and_cache():
    jobs = JobManager(workers=1)
    try:
        bad = jobs.submit({"brink": "0.2"})
        assert bad["status"] == "invalid_input" and not jobs.jobs
        m = _circle_model()
        st = jobs.submit(m)
        assert st["status"] in ("queued", "running", "done")
        st = _wait_done(jobs, st["job_id"])
        assert st["status"] == "done"
        r = jobs.result(st["job_id"])
        assert r["results"]["bishop"]["factor_of_safety"] == pytest.approx(
            api.run(m)["results"]["bishop"]["factor_of_safety"], rel=1e-12)
        again = jobs.submit(m)
        assert again["status"] == "done" and again.get("from_cache") is True
        assert jobs.status("nope")["status"] == "unknown_job"
    finally:
        jobs.shutdown()


def test_estimate_counts_the_grid():
    e = estimate(str(EX))
    assert e["grid_circles"] == 21 * 21 * 11


def test_mcp_run_returns_a_job_when_it_takes_longer_than_the_wait():
    mcp = pytest.importorskip("mcp")
    import anyio
    from mcp.shared.memory import create_connected_server_and_client_session
    from brink.mcp_server import build_server
    m = _circle_model()

    async def go():
        srv = build_server()
        try:
            async with create_connected_server_and_client_session(srv._mcp_server) as s:
                names = {t.name for t in (await s.list_tools()).tools}
                assert {"brink_job_status", "brink_job_result", "brink_job_cancel"} <= names
                r = await s.call_tool("brink_run", {"model": m, "wait_seconds": 0, "figure": False})
                st = json.loads(r.content[0].text)
                assert st["status"] in ("queued", "running") and st["job_id"]
                r2 = await s.call_tool("brink_job_result", {"job_id": st["job_id"], "model": m,
                                                            "figure": False, "wait_seconds": 120})
                res = json.loads(r2.content[0].text)
                assert res["results"]["bishop"]["converged"]
                assert "### Results" in r2.content[1].text
        finally:
            srv._brink_jobs.shutdown()
    anyio.run(go)
