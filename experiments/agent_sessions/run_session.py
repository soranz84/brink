"""Run one recorded agent session: a fresh, headless Claude Code instance
that can use only brink (MCP server) and brink's skill, given one task.

    python experiments/agent_sessions/run_session.py TASK [--repeat N]
        [--model MODEL] [--budget USD] [--max-turns N]

TASK is a file name in tasks/ (e.g. A1_acads.md).  Each session:

* runs in a new empty working folder that contains only the skill
  (.claude/skills/brink, copied from skills/brink);
* has no built-in tools except Skill and Read (since 1 Jan 2027: the skill has
  reference pages; no shell, no writing), and only the brink MCP server (--strict-mcp-config); its permission covers the
  brink tools only;
* loads project settings only (no user settings, memories or CLAUDE.md of the
  person running it);
* is capped in cost (--max-budget-usd) and turns.

The full event stream (stream-json) is saved to
runs/<task>/<UTC time>_<n>.jsonl, with a summary (tool calls, cost, duration,
final answer) in the matching .summary.json.  Nothing in a transcript is
edited; sessions that fail are kept and reported as failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BRINK_TOOLS = ["mcp__brink__brink_schema", "mcp__brink__brink_validate",
               "mcp__brink__brink_plot_model", "mcp__brink__brink_run",
               # (16 Dec 2026, issue #11) tools added after the December runs
               "mcp__brink__brink_verify", "mcp__brink__brink_job_status",
               "mcp__brink__brink_job_result", "mcp__brink__brink_job_cancel"]
#: the benchmark's model, pinned so that results stay comparable (owner's
#: choice, 16 Dec 2026); --model overrides it
DEFAULT_MODEL = "claude-opus-5-5"


def redact(path: Path) -> None:
    """Replace the home folder of the person running the session (it contains
    the user name) by '~' in a saved transcript, in its plain and its
    JSON-escaped spelling.  Only this path prefix is changed."""
    home = str(Path.home())
    t = path.read_text(encoding="utf-8")
    dashed = home.replace(":", "-").replace("\\", "-").replace("/", "-")   # Claude's project-folder name
    for h in {home, home.replace("\\", "/"), json.dumps(home)[1:-1]}:
        t = t.replace(h, "~")
    t = t.replace(dashed, "~")
    path.write_text(t, encoding="utf-8")


def run_one(task: Path, out_dir: Path, n: int, model: str | None, budget: float,
            max_turns: int) -> dict:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_dir / f"{stamp}_{n}.jsonl"
    with tempfile.TemporaryDirectory(prefix="brink_session_") as wd:
        wd = Path(wd)
        (wd / ".claude" / "skills").mkdir(parents=True)
        shutil.copytree(REPO / "skills" / "brink", wd / ".claude" / "skills" / "brink")
        mcp = {"mcpServers": {"brink": {"command": sys.executable, "args": ["-m", "brink", "mcp"]}}}
        (wd / "mcp.json").write_text(json.dumps(mcp), encoding="utf-8")
        cmd = ["claude", "-p", task.read_text(encoding="utf-8"),
               "--output-format", "stream-json", "--verbose",
               "--mcp-config", str(wd / "mcp.json"), "--strict-mcp-config",
               "--tools", "Skill,Read",
               "--allowedTools", ",".join(BRINK_TOOLS + ["Skill"]),
               "--setting-sources", "project",
               "--no-session-persistence",
               "--max-budget-usd", str(budget), "--max-turns", str(max_turns)]
        if model:
            cmd += ["--model", model]
        t0 = dt.datetime.now(dt.timezone.utc)
        with out.open("w", encoding="utf-8") as f:
            proc = subprocess.run(cmd, cwd=wd, stdout=f, stderr=subprocess.PIPE, text=True,
                                  encoding="utf-8")
        t1 = dt.datetime.now(dt.timezone.utc)
    redact(out)
    events = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    calls = []
    for e in events:
        if e.get("type") == "assistant":
            for c in (e.get("message") or {}).get("content", []):
                if c.get("type") == "tool_use":
                    calls.append(c.get("name"))
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    summary = {
        "task": task.name, "repeat": n, "transcript": out.name, "started_utc": t0.isoformat(),
        "seconds": round((t1 - t0).total_seconds(), 1), "exit_code": proc.returncode,
        "stderr_tail": proc.stderr[-2000:], "model": init.get("model", model or "default"),
        "claude_code_version": init.get("claude_code_version"),
        "tools_available": init.get("tools"), "skills_available": init.get("skills"),
        "mcp_servers": init.get("mcp_servers"),
        "tool_calls": calls, "brink_runs": sum(c == "mcp__brink__brink_run" for c in calls),
        "cost_usd": result.get("total_cost_usd"), "num_turns": result.get("num_turns"),
        "is_error": result.get("is_error"), "subtype": result.get("subtype"),
        "final_answer": result.get("result"),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--budget", type=float, default=5.0, help="USD per session")
    ap.add_argument("--max-turns", type=int, default=80)
    a = ap.parse_args()
    task = HERE / "tasks" / a.task
    out_dir = HERE / "runs" / task.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    for n in range(1, a.repeat + 1):
        s = run_one(task, out_dir, n, a.model, a.budget, a.max_turns)
        print(json.dumps({k: s[k] for k in ("task", "repeat", "transcript", "seconds", "exit_code",
                                            "brink_runs", "cost_usd", "subtype")}))


if __name__ == "__main__":
    main()
