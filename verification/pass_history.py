"""Verification problems that pass, over time (for the progress reports).

For every archived batch (results/slim/batch_*.json) and the current one
(results/slim/batch.json) this counts the verification problems whose ledger
verdict is "pass", with the ledger's CURRENT rules (verification/
make_reports.py: primary model file, headline method, acceptance
|d| <= max(0.005, 0.5 %), no comparison across surface types) and the
current published values, so that the curve shows progress of the engine,
not changes of the bookkeeping.  It also counts passing method-level
comparisons.

The time of a batch is the modification time of its file: for the current
batch the end of its run; for an archive the moment it was archived, i.e. the
start of the run that replaced it.

    python verification/pass_history.py

writes results/pass_history.csv and report/figs/pass_history.pdf; every
progress report includes the figure (AGENTS.md: progress reports).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from verification.make_reports import (PUB, PUBFILE, norm_pub, pick_primary, problem_of,  # noqa: E402
                                       sane, surface_mismatch, verdict)

METHODS = ("bishop", "spencer", "gle", "janbu", "janbu_simpl", "corps1", "corps2",
           "lowe_karafiath", "fellenius")


def counts(batch: list[dict], published: dict, by_file: dict) -> tuple[int, int]:
    """(problems whose ledger verdict is pass, passing method comparisons)."""
    by_problem = defaultdict(list)
    for r in batch:
        pid = problem_of(r["file"])
        if pid is not None:
            by_problem[pid].append(r)
    n_vp = n_cmp = 0
    for pid, cands in by_problem.items():
        def pub_of(c, pid=pid):
            return by_file.get(c["file"].replace("slope stability ", "")) or published.get(pid, {})
        e = pick_primary(cands, comparable=lambda c: surface_mismatch(c, pub_of(c)) is None)
        if e is None or e.get("status") != "ok":
            continue
        v = (e.get("best") or {}).get("values") or {}
        pu = pub_of(e)
        if surface_mismatch(e, pu):
            continue
        # headline method as in the ledger
        m_ = next((m for m in METHODS if sane(v.get(m)) and pu.get(m) is not None), None)
        if m_ is not None and verdict(v[m_], pu[m_])[0] == "pass":
            n_vp += 1
        for m in METHODS:
            if pu.get(m) is not None and sane(v.get(m)) and verdict(v[m], pu[m])[0] == "pass":
                n_cmp += 1
    return n_vp, n_cmp


def main() -> None:
    published = {int(k): norm_pub(v) for k, v in json.loads(PUB.read_text()).items()}
    by_file = {k: norm_pub(v) for k, v in json.loads(PUBFILE.read_text()).items()
               if not k.startswith("_")}
    files = sorted((ROOT / "results" / "slim").glob("batch_*.json")) + \
        [ROOT / "results" / "slim" / "batch.json"]
    rows = []
    for f in files:
        t = dt.datetime.fromtimestamp(f.stat().st_mtime)
        vp, cmp_ = counts(json.loads(f.read_text()), published, by_file)
        rows.append((t, f.name, vp, cmp_))
    rows.sort()
    out = ROOT / "results" / "pass_history.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "batch", "problems_passing", "comparisons_passing"])
        for t, name, vp, c in rows:
            w.writerow([t.isoformat(timespec="minutes"), name, vp, c])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ts = [r[0] for r in rows]
    vps = [r[2] for r in rows]
    ax.step(ts, vps, where="post", color="#1f5fa8", lw=1.6)
    ax.plot(ts, vps, "o", color="#1f5fa8", ms=4)
    for t, v in zip(ts[-1:], vps[-1:]):
        ax.annotate(f"{v}", (t, v), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_ylabel("verification problems passing")
    ax.set_xlabel("date and time of the batch (2026)")
    ax.set_ylim(0, max(vps) * 1.15 + 1)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.grid(True, color="0.88", lw=0.6)
    ax.set_title("Slide verification set: problems whose ledger verdict is pass",
                 fontsize=9)
    fig.tight_layout()
    fig_path = ROOT / "report" / "figs" / "pass_history.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    for t, name, vp, c in rows:
        print(f"{t:%Y-%m-%d %H:%M}  {vp:3d} problems  {c:3d} comparisons  {name}")
    print(f"wrote {out} and {fig_path}")


if __name__ == "__main__":
    main()
