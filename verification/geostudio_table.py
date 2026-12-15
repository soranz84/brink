"""LaTeX tables of the GeoStudio comparison (results/geostudio/compare.json,
written by verification/run_geostudio.py) for report/overview.tex.

    python verification/geostudio_table.py
"""
from __future__ import annotations

import collections
import json
import os
import re

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "..", "results", "geostudio", "compare.json")
OUT = os.path.join(HERE, "..", "report", "tables")

NAMES = {"ordinary": "Ordinary", "bishop": "Bishop", "spencer": "Spencer", "gle": "GLE"}


def tex(s: str) -> str:
    return re.sub(r"([#&_%$])", r"\\\1", s)


def _reason_group(r: str) -> str:
    """One line per kind of reason (material names dropped)."""
    r = re.sub(r"^material '[^']*': ", "", r)
    r = re.sub(r"\(phi_b [^)]*\)", "(phi_b)", r)
    r = re.sub(r"r_u differs between materials .*", "r_u differs between materials", r)
    r = re.sub(r"^material '[^']*' does not use", "a material does not use", r)
    r = re.sub(r"strength model (\S+) is not available", r"strength model \1", r)
    r = re.sub(r"^method (\S+) is not available", r"method \1", r)
    return r


def main() -> None:
    d = json.load(open(SRC, encoding="utf-8"))
    rows = d["rows"]
    done = [r for r in rows if "brink_fos" in r]
    lines = [r"\begingroup\small\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{@{}p{5.2cm}lrrrrr@{}}",
             r"\caption{brink against SLOPE/W (GeoStudio 2023.1 example files) on "
             r"SLOPE/W's critical slip surface: the factor of safety with brink's own "
             r"slices and with SLOPE/W's slice edges, and $|\lambda|$ (brink reports "
             r"$\lambda$ with the opposite sign).  $\Delta$: brink/SLOPE/W $-$ 1.}"
             r"\label{tab:geostudio}\\",
             r"\toprule",
             r"File / analysis & Method & $F$ SLOPE/W & $F$ brink & $\Delta$ & "
             r"\shortstack[r]{$\Delta$ same\\slices} & "
             r"\shortstack[r]{$|\lambda|$ SLOPE/W\\/ brink} \\",
             r"\midrule\endhead"]
    for r in done:
        lg, lb = r.get("geostudio_lambda"), r.get("brink_lambda")
        lam = (f"{abs(lg):.3f} / {abs(lb):.3f}" if lg is not None and lb is not None else "--")
        fb = r["brink_fos"]
        name = tex(r["file"][:-4]) + r" / " + tex(r["analysis"])
        if r["surface"] != "circle":
            name += r" \emph{(" + tex(r["surface"]) + ")}"
        if fb is None:
            lines.append(f"{name} & {NAMES[r['brink_method']]} & {r['geostudio_fos']:.4f} & "
                         rf"\multicolumn{{4}}{{l}}{{no result: {tex(r['status'])}}} \\")
            continue
        lines.append(f"{name} & {NAMES[r['brink_method']]} & {r['geostudio_fos']:.4f} & "
                     f"{fb:.4f} & {100 * r['rel_diff']:+.2f}\\% & "
                     f"{100 * r['rel_diff_same_slices']:+.3f}\\% & {lam} \\\\")
    lines += [r"\bottomrule", r"\end{longtable}", r"\endgroup"]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "geostudio.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    # why the other analyses were not compared (first reason of each)
    cnt = collections.Counter()
    for r in rows:
        if r.get("status") in ("unsupported", "read_error", "invalid_input"):
            cnt[_reason_group(r["reasons"][0])] += 1
    t = [r"\begin{longtable}{@{}p{12cm}r@{}}",
         r"\caption{SLOPE/W analyses of the example files not compared, by the first "
         r"reason the reader gives (an analysis can have several).}"
         r"\label{tab:geostudio-skip}\\",
         r"\toprule Reason & Analyses \\ \midrule\endhead"]
    t += [f"{tex(k)} & {n} \\\\" for k, n in cnt.most_common()]
    t += [r"\midrule", f"Total not compared & {sum(cnt.values())} \\\\",
          f"Compared (Table~\\ref{{tab:geostudio}}) & {len(done)} \\\\",
          r"\bottomrule", r"\end{longtable}"]
    with open(os.path.join(OUT, "geostudio_skips.tex"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(t) + "\n")
    print(f"{len(done)} compared, {sum(cnt.values())} not; tables written to {OUT}")


if __name__ == "__main__":
    main()
