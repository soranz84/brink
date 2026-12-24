"""LaTeX table of the groundwater verification (rift seepage vs Slide2).

    python verification/groundwater_table.py [RIFT_RESULTS.json]

Reads ``verification/slide_groundwater/results.json`` of the rift repository
(default: ``$RIFT_DIR`` or ``../../rift`` next to this repository) and writes
``report/tables/groundwater.tex``.  The seepage solver lives in rift; brink only
reports it.  Classes as in rift's ``table.py`` (largest difference of total head
at Slide's nodes, relative to the range of Slide's heads): matches <= 1e-4,
agrees <= 1e-2, differs > 1e-2.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RIFT = Path(os.environ.get("RIFT_DIR", ROOT.parents[1] / "rift"))
OUT = ROOT / "report" / "tables" / "groundwater.tex"


def klass(r: dict) -> str:
    if "stages" in r or r.get("transient"):
        return klass_transient(r)
    st = r.get("status", "")
    if st.startswith("skipped"):
        return "transient, not run"
    if st.startswith("error"):
        return "error"
    if not r.get("converged", False):
        return "not converged"
    if not r.get("comparable", True):
        return "not comparable"
    v = r["max_rel_dh"]
    return "matches" if v <= 1e-4 else ("agrees" if v <= 1e-2 else "differs")


def klass_transient(r: dict) -> str:
    """Transient files (rift's results_transient.json): the worst stage end
    after the steady stage 1, same thresholds."""
    st = r.get("status", "")
    if st.startswith("not comparable"):
        return "not comparable"
    if st.startswith("skipped"):
        return "transient, not run"
    if st.startswith("error"):
        return "error"
    if r.get("message"):
        return "not converged"
    v = r["worst_transient_max_rel_dh"]
    return "matches" if v <= 1e-4 else ("agrees" if v <= 1e-2 else "differs")


MARK = {"matches": r"\textcolor{okg}{pass} (matches)", "agrees": r"\textcolor{okg}{pass}",
        "differs": r"\textcolor{warn}{flag}", "not converged": r"\textcolor{warn}{flag} (not conv.)",
        "not comparable": "n/c$^1$", "transient, not run": "not run$^2$", "error": "error"}
#: acceptance rule: largest |h_rift - h_slide| at Slide's nodes <= 1 % of
#: the range of Slide's heads ("agrees"; "matches" <= 1e-4)
ACCEPT = 1e-2
KMODEL = {"simple-as-saturated": "Simple$^1$", "table": "table", "gardner": "Gardner",
          "van_genuchten": "van Genuchten", "constant": "constant"}


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        RIFT / "verification" / "slide_groundwater" / "results.json"
    recs = json.loads(src.read_text(encoding="utf-8"))
    tsrc = src.parent / "results_transient.json"
    if tsrc.exists():
        trans = {r["file"]: {**r, "transient": True} for r in json.loads(tsrc.read_text(encoding="utf-8"))}
        recs = [trans.get(r["file"], r) for r in recs]
    counts = Counter(klass(r) for r in recs)
    rows = []
    for r in recs:
        name = r["file"].replace("groundwater ", "").replace(".slim", "").replace("_", r"\_").replace("#", r"\#")
        k = klass(r)
        if "stages" in r:
            km = ", ".join(KMODEL.get(m, m) for m in r.get("models", []))
            notes = (("$^3$" if r.get("message_stage1") else "")
                     + ("$^4$" if r.get("step_rule") else "")
                     + ("$^5$" if r.get("time_function") else ""))
            mean = max(s["mean_rel_dh"] for s in r["stages"][1:])
            rows.append(f"{name} & {km}, transient ({len(r['stages'])} stages) & & & "
                        f"{r['worst_transient_max_rel_dh']:.1e} & {mean:.1e} & {MARK[k]}{notes} \\\\")
        elif r.get("transient"):
            rows.append(f"{name} & transient & & & & & {MARK[k]} \\\\")
        elif "max_rel_dh" in r:
            km = ", ".join(KMODEL.get(m, m) for m in r.get("models", []))
            rows.append(f"{name} & {km} & {r['n_nodes']} & {r.get('seepage_candidates', 0)} & "
                        f"{r['max_rel_dh']:.1e} & {r['mean_rel_dh']:.1e} & {MARK[k]} \\\\")
        else:
            rows.append(f"{name} & & & & & & {MARK[k]} \\\\")
    summ = ", ".join(f"{k} {counts[k]}" for k in
                     ("matches", "agrees", "differs", "not converged", "not comparable",
                      "transient, not run") if counts.get(k))
    n_pass = counts.get("matches", 0) + counts.get("agrees", 0)
    n_cmp = n_pass + counts.get("differs", 0) + counts.get("not converged", 0)
    summ = f"{n_pass} of {n_cmp} comparable files pass ({summ})"
    # summary table (one row per verdict class), for the overview
    rows_s = [("pass: matches Slide ($\\le10^{-4}$)", counts.get("matches", 0)),
              ("pass: agrees within 1\\%", counts.get("agrees", 0)),
              ("flag: differs by more than 1\\%", counts.get("differs", 0)),
              ("flag: rift does not converge", counts.get("not converged", 0)),
              ("not comparable: Slide's undocumented ``Simple'' function", counts.get("not comparable", 0)),
              ("not run: transient boundary condition with a time function",
               counts.get("transient, not run", 0))]
    (OUT.parent / "groundwater_summary.tex").write_text(
        "% generated by verification/groundwater_table.py -- do not edit by hand\n"
        "\\begin{center}\\begin{tabular}{lr}\\toprule Verdict & Model files \\\\ \\midrule\n"
        + "\n".join(f"{a} & {b} \\\\" for a, b in rows_s)
        + f"\n\\midrule Total & {len(recs)} \\\\\n\\bottomrule\\end{{tabular}}\\end{{center}}\n",
        encoding="utf-8")
    tex = [r"% generated by verification/groundwater_table.py -- do not edit by hand",
           r"{\small\setlength{\tabcolsep}{4pt}",
           r"\begin{longtable}{@{}llrrrrl@{}}",
           r"\caption{Groundwater verification (Slide2 Groundwater Verification Manual, "
           r"36 model files): rift's seepage solvers (steady; transient: rift.transient) on "
           r"Slide's own mesh and boundary conditions, compared node by node with Slide's "
           r"total heads.  $\max|\Delta h|$ and mean $|\Delta h|$ are relative to the range "
           r"of Slide's heads (transient: worst stage end after the steady stage 1, range "
           r"over all stages); matches $\le10^{-4}$, agrees $\le10^{-2}$.  Summary: "
           + summ + r".}"
           r"\label{tab:groundwater}\\",
           r"\toprule",
           r"File & Conductivity & Nodes & Seepage nodes & $\max|\Delta h|$ & mean $|\Delta h|$ & \\",
           r"\midrule\endfirsthead",
           r"\toprule File & Conductivity & Nodes & Seepage nodes & $\max|\Delta h|$ & "
           r"mean $|\Delta h|$ & \\ \midrule\endhead",
           r"\bottomrule\endfoot"] + rows + [
           r"\end{longtable}}",
           r"\noindent{\small $^1$\,Slide's ``Simple'' conductivity function is not "
           r"documented; rift treats such material as saturated, which is not comparable "
           r"where Slide's solution has negative pressure heads (transient \#017: its "
           r"``Simple'' water-content function).  $^2$\,A boundary condition with a time "
           r"function, not read yet.  $^3$\,rift's steady stage 1 did not converge (the "
           r"transient stages start from its last iterate).  $^4$\,The deck gives 0 time "
           r"steps; rift takes Slide's own step times from its solver log.  $^5$\,Boundary "
           r"heads with a time function whose definition is not in the file, taken as "
           r"constant because Slide's heads at those nodes equal the deck's values at every "
           r"stage end; stage 1 is not solved, the initial heads are the deck's pore "
           r"pressures.}", ""]
    OUT.write_text("\n".join(tex), encoding="utf-8")
    print(f"wrote {OUT}: {summ}")


if __name__ == "__main__":
    main()
