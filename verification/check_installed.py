"""Check an installed brink (not the repository): commands, one analysis, a
figure and the MCP server with the agent skill.  Run it with the Python of the
environment, from a folder outside the repository."""
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path


def main() -> None:
    import brink
    where = Path(brink.__file__).resolve()
    assert "site-packages" in where.parts, f"not the installed package: {where}"
    from brink import _kernels
    assert _kernels.HAVE_NUMBA, "numba is missing: analyses would be much slower"
    bin_dir = str(Path(sys.executable).parent)
    for name in ("brink", "brink-slope"):
        exe = shutil.which(name, path=bin_dir)
        assert exe, f"command {name} is missing"
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, check=True).stdout
        assert brink.__version__ in out
    model = resources.files("brink").joinpath("examples/acads_1a.yaml").read_text(encoding="utf-8")
    asyncio.run(_mcp(shutil.which("brink-slope", path=bin_dir), model))
    print("brink", brink.__version__, "installed package works")


async def _mcp(exe: str, model: str) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    async with stdio_client(StdioServerParameters(command=exe, args=["mcp"])) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            skill = (await s.read_resource("brink://skill")).contents[0].text
            assert skill.startswith("---") and "name: brink" in skill, "the agent skill is missing"
            page = (await s.read_resource("brink://skill/results")).contents[0].text
            assert "converged" in page, "the pages of the agent skill are missing"
            guide = (await s.call_tool("brink_schema", {})).content[0].text
            assert "ground_surface" in guide and "supports" in guide, "the format guide is missing"
            ans = await s.call_tool("brink_validate", {"model": model})
            assert not ans.isError and json.loads(ans.content[0].text)["status"] == "valid", ans
            ans = await s.call_tool("brink_plot_model", {"model": model})
            assert not ans.isError and any(c.type == "image" for c in ans.content), ans
            small = model
            for old, new in (("[bishop, spencer, gle, janbu_corrected, ordinary]", "[bishop]"),
                             ("intervals: [20, 20]", "intervals: [5, 5]")):
                assert old in small
                small = small.replace(old, new)
            ans = json.loads((await s.call_tool("brink_run", {"model": small, "figure": False}))
                             .content[0].text)
            for _ in range(5):            # a slow computer: the analysis runs on as a job
                if ans["status"] not in ("running", "queued"):
                    break
                ans = json.loads((await s.call_tool("brink_job_result", {
                    "job_id": ans["job_id"], "figure": False})).content[0].text)
            f = ans.get("results", {}).get("bishop")
            with tempfile.TemporaryDirectory() as t:
                out = Path(t) / "report.html"
                ans = await s.call_tool("brink_report", {"model": small, "path": str(out)})
                assert not ans.isError and out.stat().st_size > 50_000, ans
            # a coarse grid: at or slightly above the 0.987 of the full one
            assert f and f["converged"] and 0.98 < f["factor_of_safety"] < 1.05, ans


if __name__ == "__main__":
    main()
