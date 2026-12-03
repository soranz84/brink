"""Text progress bar for a running slim batch.

Counts per-file results in results/slim/one/ written after the batch start
marker (results/slim/.batch_started, touched when the batch is launched),
against the number of .slim files in the verification folder.

    python verification/progress.py            # one snapshot
    python verification/progress.py --watch 60 # refresh every 60 s
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ONE = ROOT / "results" / "slim" / "one"
MARK = ROOT / "results" / "slim" / ".batch_started"
MODELS = ROOT.parent / "Slope Stability Verification"


def snapshot() -> str:
    total = len(list(MODELS.glob("*.slim")))
    if not MARK.exists():
        return "no batch start marker (results/slim/.batch_started)"
    t0 = MARK.stat().st_mtime
    done = sorted((p for p in ONE.glob("*.json") if p.stat().st_mtime > t0),
                  key=lambda p: p.stat().st_mtime)
    n = len(done)
    counts: dict[str, int] = {}
    for p in done:
        try:
            st = json.loads(p.read_text()).get("status", "?")
        except Exception:
            st = "unreadable"
        counts[st] = counts.get(st, 0) + 1
    width = 40
    fill = int(width * n / total) if total else 0
    bar = "#" * fill + "-" * (width - fill)
    el = time.time() - t0
    eta = ""
    if n:
        rest = el / n * (total - n)
        eta = f"  elapsed {el/60:.0f} min, ETA ~{rest/60:.0f} min"
    last = done[-1].stem if done else "-"
    tally = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
    return (f"[{bar}] {n}/{total} ({100*n/max(total,1):.0f} %){eta}\n"
            f"  {tally or 'nothing finished yet'}; last finished: {last}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--watch":
        dt = float(sys.argv[2])
        while True:
            print(time.strftime("%H:%M:%S"), snapshot(), flush=True)
            time.sleep(dt)
    else:
        print(snapshot())
