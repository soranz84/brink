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


def groundwater_history() -> list[tuple]:
    """(time, files passing, comparable files) of the Groundwater manual:
    the dated records of results/groundwater_history.csv (from the progress
    reports; rift's results file has one version in git) and, if rift's
    current results are found, the count from them now (rules of
    verification/groundwater_table.py: largest head difference <= 1% of the
    range of Slide's heads)."""
    out = []
    with (ROOT / "results" / "groundwater_history.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.append((dt.datetime.fromisoformat(r["date"]), int(r["files_passing"]),
                        int(r["files_comparable"])))
    try:
        from verification.groundwater_table import RIFT, klass
        src = RIFT / "verification" / "slide_groundwater" / "results.json"
        recs = json.loads(src.read_text(encoding="utf-8"))
        ks = [klass(r) for r in recs]
        n_pass = sum(k in ("matches", "agrees") for k in ks)
        n_cmp = n_pass + sum(k in ("differs", "not converged") for k in ks)
        t = dt.datetime.fromtimestamp(src.stat().st_mtime)
        if t > out[-1][0]:
            out.append((t, n_pass, n_cmp))
    except (OSError, ValueError):
        pass
    return sorted(out)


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

    gw = groundwater_history()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, (ax, ax2, ax3) = plt.subplots(3, 1, figsize=(6.4, 6.6), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1, 0.8], "hspace": 0.24})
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
    # groundwater manual: model files passing (rift on Slide's own meshes),
    # a separate verification set with its own acceptance rule
    #: Groundwater #007 with strength added: factor of safety with seepage
    #: against Slide2 (verification/seepage_stability_007.py, 15 Dec 2026)
    fs_t = dt.datetime(2026, 12, 15, 20, 0)
    gt = [g[0] for g in gw] + [max(ts[-1], gw[-1][0], fs_t)]
    gv = [g[1] for g in gw] + [gw[-1][1]]
    ax3.step(gt, gv, where="post", color="#2a9d8f", lw=1.6)
    ax3.plot([g[0] for g in gw], [g[1] for g in gw], "s", color="#2a9d8f", ms=3.5)
    ax3.annotate(f"{gw[0][1]} of {gw[0][2]}", (gw[0][0], gw[0][1]), textcoords="offset points",
                 xytext=(0, 6), fontsize=8, ha="center")
    ax3.annotate(f"{gw[-1][1]} of {gw[-1][2]}\ncomparable files", (gt[-1], gv[-1]),
                 textcoords="offset points", xytext=(-4, -24), fontsize=8, ha="right")
    ax3.axvspan(ts[0], gw[0][0], color="0.93", lw=0)
    ax3.text(ts[0] + (gw[0][0] - ts[0]) / 2, 9, "no seepage solver\n(files refused)",
             fontsize=7.5, ha="center", va="center", color="0.35")
    if fs_t <= gt[-1]:
        ax3.plot([fs_t], [gv[-1]], "*", color="#e76f51", ms=9, zorder=5)
        ax3.annotate("#007: F with seepage\nwithin 0.3% of Slide", (fs_t, gv[-1]),
                     textcoords="offset points", xytext=(-8, 8), fontsize=7.5, ha="right",
                     color="#b5452c")
    ax3.set_ylabel("groundwater files\npassing")
    ax3.set_ylim(0, 21)
    ax3.grid(True, color="0.88", lw=0.6)
    ax3.set_title("Groundwater manual: rift on Slide's meshes, largest head difference "
                  "<= 1% of the head range", fontsize=8.5)
    ax3.set_xlabel("date (2026)")
    ax3.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax3.xaxis.set_minor_locator(mdates.DayLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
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
