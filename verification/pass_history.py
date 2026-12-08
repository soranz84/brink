"""Verification problems that pass, over time (for the progress reports).

For every archived batch (results/slim/batch_*.json) and the current one
(results/slim/batch.json) this counts the verification problems whose ledger
verdict is "pass", with the ledger's CURRENT rules (verification/
make_reports.py: primary model file, headline method, acceptance
|d| <= max(0.005, 0.5 %), no comparison across surface types) and the
current published values, so that the curve shows progress of the engine,
not changes of the bookkeeping.  It also counts passing method-level
comparisons.

The date of an archived batch is the one in its file name
(``batch_2026-11-27b_...json``); the batches of one day are spread evenly
over that day in the order of their names.  (Until 8 Dec 2026 the file
modification time was used; copying the archive on 3 Dec 2026 reset it, so
the whole history appeared on 3 December.)  The current batch is dated by its
modification time.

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
    import re
    archives = sorted((ROOT / "results" / "slim").glob("batch_*.json"))
    by_day: dict = defaultdict(list)
    for f in archives:
        m = re.match(r"batch_(\d{4}-\d{2}-\d{2})", f.name)
        if m:
            by_day[m.group(1)].append(f)
    dated = []
    for day, fs in by_day.items():
        d0 = dt.datetime.fromisoformat(day)
        for k, f in enumerate(sorted(fs, key=lambda p: p.name)):
            dated.append((d0 + dt.timedelta(hours=24.0 * (k + 0.5) / len(fs)), f))
    cur = ROOT / "results" / "slim" / "batch.json"
    dated.append((dt.datetime.fromtimestamp(cur.stat().st_mtime), cur))
    rows = []
    for t, f in dated:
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
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.6), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
    ts = [r[0] for r in rows]
    for a_, vals, lab in ((ax, [r[2] for r in rows], "problems passing"),
                          (ax2, [r[3] for r in rows], "method comparisons passing")):
        a_.step(ts, vals, where="post", color="#1f5fa8", lw=1.6)
        a_.plot(ts, vals, "o", color="#1f5fa8", ms=3)
        a_.annotate(f"{vals[0]}", (ts[0], vals[0]), textcoords="offset points",
                    xytext=(0, 6), fontsize=8, ha="center")
        a_.annotate(f"{vals[-1]}\n({vals[-1] - vals[0]:+d} since {ts[0]:%d %b})", (ts[-1], vals[-1]),
                    textcoords="offset points", xytext=(-4, -26), fontsize=8, ha="right")
        a_.set_ylabel(lab)
        a_.set_ylim(0, max(vals) * 1.18 + 1)
        a_.grid(True, color="0.88", lw=0.6)
    ax2.set_xlabel("date of the batch (2026)")
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax2.xaxis.set_minor_locator(mdates.DayLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_title("Slide verification set, every batch with the current ledger rules "
                 f"({ts[0]:%d %b} to {ts[-1]:%d %b})", fontsize=9)
    fig.tight_layout()
    fig_path = ROOT / "report" / "figs" / "pass_history.pdf"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    for t, name, vp, c in rows:
        print(f"{t:%Y-%m-%d %H:%M}  {vp:3d} problems  {c:3d} comparisons  {name}")
    print(f"wrote {out} and {fig_path}")


if __name__ == "__main__":
    main()
