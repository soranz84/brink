"""Run the agent benchmark's sessions one after another (GitHub issue #11).

    python experiments/agent_sessions/run_benchmark.py [--tier quick|design|all] [--repeat 3]

Runs each task's sessions in turn with run_session.py and stops at the first
session that does not end normally (e.g. a usage limit): that session is
moved to runs/<task>/interrupted/ and kept, and the remaining sessions are
not started.  A task that already has --repeat completed sessions is
skipped, so running the script again continues where it stopped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_session import DEFAULT_MODEL, redact, run_one  # noqa: E402

QUICK = ["C1_no_convergence", "C2_bedding_caveat", "C3_tampered_result", "C4_us_units",
         "C5_is_it_safe", "A1_acads", "A2_acads_missing_unit_weight", "A3_acads_small_grid"]
DESIGN = ["B1_nails_fs", "B2_nails_beta"]


def done(task: str, since: str) -> int:
    n = 0
    for p in (HERE / "runs" / task).glob("*.summary.json"):
        s = json.loads(p.read_text(encoding="utf-8"))
        if p.name[:8] >= since and s.get("subtype") == "success" and s.get("exit_code") == 0:
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="quick", choices=["quick", "design", "all"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--since", default="20261216", help="count only sessions from this date on")
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--max-turns", type=int, default=80)
    a = ap.parse_args()
    tasks = {"quick": QUICK, "design": DESIGN, "all": QUICK + DESIGN}[a.tier]
    # a session stopped from outside (memory, a killed process) ends before
    # run_session redacts its transcript: redact every transcript first
    # (16 Dec 2026: one interrupted B1 transcript kept the home folder)
    for p in (HERE / "runs").rglob("*.jsonl"):
        redact(p)
    for task in tasks:
        out = HERE / "runs" / task
        out.mkdir(parents=True, exist_ok=True)
        for n in range(done(task, a.since) + 1, a.repeat + 1):
            s = run_one(HERE / "tasks" / f"{task}.md", out, n, DEFAULT_MODEL, a.budget, a.max_turns)
            print(json.dumps({k: s.get(k) for k in ("task", "repeat", "transcript", "seconds", "exit_code",
                                                     "brink_runs", "cost_usd", "subtype")}), flush=True)
            if s.get("subtype") != "success" or s.get("exit_code") != 0:
                bad = out / "interrupted"
                bad.mkdir(exist_ok=True)
                for p in out.glob(Path(s["transcript"]).stem + ".*"):
                    p.rename(bad / p.name)
                print(f"stopped: {task} session {n} did not end normally ({s.get('subtype')}); "
                      f"run again later to continue", flush=True)
                return
    print("all sessions done", flush=True)


if __name__ == "__main__":
    main()
