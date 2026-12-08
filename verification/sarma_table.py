"""LaTeX table of the Sarma verification (separate from the main ledger).

    python verification/sarma_table.py [--frozen <tag>]

Reads results/sarma/check.json (verification/sarma_check.py) and writes
report/tables/sarma.tex (and report/tables/sarma_<tag>.tex with --frozen).

Published values: Rocscience, Slide Slope Stability Verification (Sarma
Method), 2016, Tables 1.2-9.2 ("Slide Factor of Safety" column).  Reference
column of the manual (other authors) is not used, as in the main ledger.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# file -> (problem label, published Slide FS, note)
PUBLISHED = {
    "slope stability sarma #001 part 1.slim": ("1, 3 wedges", 1.382, "Table 1.2"),
    "slope stability sarma #001 part 2.slim": ("1, 8 wedges", 1.324,
                                              "Table 1.2 (``seven slices''; the file has 8 wedges)"),
    "slope stability sarma #002.slim": ("2, 6 wedges", 1.115, "Table 2.2"),
    "slope stability sarma #003.slim": ("3, surface 2", 1.508, "Table 3.2"),
    "slope stability sarma #004.slim": ("4, drained", 1.198, "Table 4.2"),
    "slope stability sarma #004 with watertable.slim": ("4, water table", 0.434, "Table 4.2"),
    "slope stability sarma #005.slim": ("5", 1.091, "Table 5.2"),
    "slope stability sarma #006.slim": ("6", 2.164, "Table 6.2"),
    "slope stability sarma #007.slim": ("7", 1.175, "Table 7.2"),
    "slope stability sarma #008.slim": ("8 (vertical, 1973)", 1.263, "Table 8.2"),
    "slope stability sarma #009.slim": ("9 (vertical, 1973)", 1.438, "Table 9.2"),
}


def passes(f, ref):
    return abs(f - ref) <= max(0.005, 0.005 * ref)


def fmt(v, nd=4):
    return "--" if v is None else f"{v:.{nd}f}"


def pct(v):
    return "--" if v is None else f"{v:+.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", default=None)
    a = ap.parse_args()
    recs = json.loads((ROOT / "results" / "sarma" / "check.json").read_text())
    rows = []
    n_pass = n_cmp = 0
    for r in recs:
        label, pub, src = PUBLISHED.get(r["file"], (r["file"], None, ""))
        g = dict(r.get("global", {}))
        if "slide_fs" not in g and r.get("slide_fs_global") is not None:
            g["slide_fs"] = r["slide_fs_global"]
        s0 = r.get("initial", {})
        o = r.get("optimised", {})
        if "slide_slices_uniform" in r:
            # vertical slices (Sarma 1973, uniform shape): Slide's slices
            # in the "opt. wedges" column, brink's own slicing of Slide's
            # slip surface in the "own" columns
            g = {"slide_fs": r.get("slide_fs_global"),
                 "diff_pct": r["slide_slices_uniform"].get("diff_pct")}
            o = {"diff_pct": r["brink_slices_uniform"].get("diff_pct")}
            s0 = {}
        # brink's end-to-end value on Slide's slip surface: own angle
        # optimisation where Slide optimised, else the given wedges
        if "brink_slices_uniform" in r and r["brink_slices_uniform"].get("brink_fs"):
            f_end, how = r["brink_slices_uniform"]["brink_fs"], "own sl."
        elif o.get("brink_fs") is not None:
            f_end, how = o["brink_fs"], "opt."
        elif s0.get("brink_fs") is not None:
            f_end, how = s0["brink_fs"], "fixed"
        elif g.get("brink_fs") is not None:
            f_end, how = g["brink_fs"], "fixed"
        else:
            f_end, how = None, ""
        if f_end is not None and pub is not None:
            n_cmp += 1
            ok = passes(f_end, pub)
            n_pass += ok
            verdict = r"\textcolor{okg}{pass}" if ok else r"\textcolor{warn}{flag}"
            d_pub = 100 * (f_end - pub) / pub
        else:
            verdict = r"\textcolor{warn}{not run}"
            d_pub = None
        rows.append(
            f"{label} & {fmt(pub, 3)} & {fmt(g.get('slide_fs'), 5)} & "
            f"{pct(s0.get('diff_pct'))} & {pct(g.get('diff_pct'))} & "
            f"{fmt(f_end)} {how} & {pct(o.get('diff_pct'))} & {pct(d_pub)} & {verdict}\\\\")
    body = "\n".join(rows)
    tex = rf"""\begin{{table}}[htbp]\centering\small
\caption{{Sarma verification (Slide2, Sarma Method manual): {n_pass} of {n_cmp}
comparisons within the acceptance rule.  Slide FS: published (manual) and in
the solved model file (global minimum).  Deviations in \%: brink on Slide's
starting wedges against Slide's starting FS; on Slide's optimised wedges
against Slide's global minimum; brink's own angle optimisation on Slide's slip
surface against the global minimum; brink's end-to-end value against the
published value.  Slip surfaces are Slide's (searches not verified).
Problem 7: the solved file's critical circle has the manual's centre
(39.88, 33.63) but Slide's own FS on it is 1.1659, not the manual's 1.175;
brink reproduces the file (1.1659).  Problems 8 and 9: Sarma's 1973
vertical-slice method (\texttt{{brink.sarma73}}, uniform local factor of
safety, since 8 December 2026); ``opt.\ wedges'' column: brink on Slide's
slices, ``own'' columns: brink's standard slicing of Slide's slip surface.
Problem 9's solved file (1.45955) differs from the manual (1.438) by
$+1.5\,\%$.}}
\label{{tab:sarma}}
\setlength{{\tabcolsep}}{{3.5pt}}
\begin{{tabular}}{{@{{}}lrrrrrrrl@{{}}}}
\toprule
Problem & Pub. & Solved & $\Delta_\mathrm{{start}}$ & $\Delta_\mathrm{{opt.\,wedges}}$ &
brink & $\Delta_\mathrm{{own\,opt.}}$ & $\Delta_\mathrm{{pub}}$ & \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    out = ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sarma.tex").write_text(tex, encoding="utf-8")
    if a.frozen:
        (out / f"sarma_{a.frozen}.tex").write_text(tex, encoding="utf-8")
    print(f"{n_pass}/{n_cmp} pass")


if __name__ == "__main__":
    main()
