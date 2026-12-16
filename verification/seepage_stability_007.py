"""Slope stability with seepage pore pressures: Slide2 Groundwater
Verification Problem #007 with strength added, against Slide2.

The problem's geometry, conductivities and boundary conditions are those of
verification/seepage_native.py (re-encoded from Slide's model file, not
redistributed).  The strength was added by the project owner in Slide2 (15
Dec 2026) for this comparison: both materials c' = 1 kPa, phi' = 35 deg,
unit weight 20 kN/m3 (above and below the water table), no strength from
negative pore pressure; 25 slices; Slide's circular grid search (a 20 x 20
grid, 10 radius increments) with Bishop simplified, Janbu simplified and
Janbu corrected.  Slide's results file lists every circle it analysed with
its factors of safety.

Two comparisons on Slide's circles:

* 'slide_pore_pressures': brink's stability calculation with Slide's own
  pore pressures (Slide's finite-element heads on Slide's mesh, linear in
  each triangle): checks the stability calculation with a seepage field
  alone;
* 'brink_seepage': brink's own model (format 0.5 'water.seepage', rift on
  brink's mesh): checks the whole chain.

Both on every circle Slide analysed with a valid factor of safety and on
the critical circle of each method.

    python verification/seepage_stability_007.py ["<solved groundwater #007.slim>"]
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from brink import model as bm                                   # noqa: E402
from brink.analysis import solve_circle                         # noqa: E402
from brink.fepore import FEPoreField                            # noqa: E402
from brink.geometry import Circle                               # noqa: E402
from verification.seepage_native import VP007                   # noqa: E402
from verification.slide_s01 import read_s01                     # noqa: E402

DEFAULT = Path(__file__).resolve().parents[2] / "slide_runs" / "2026-12-15" / "groundwater #007.slim"
OUT = Path(__file__).resolve().parent.parent / "results" / "seepage_stability_007.json"
#: Slide method key -> brink method
METHODS = {"bishop": "bishop", "janbu": "janbu_corrected"}
MESH = (192, 80)


def _model() -> dict:
    d = copy.deepcopy(VP007)
    for m in d["materials"].values():
        m.update(unit_weight=20.0, cohesion=1.0, friction_angle=35.0)
    d["water"]["seepage"]["mesh"] = {"columns": MESH[0], "rows": MESH[1]}
    d["analysis"] = {"methods": list(METHODS.values()), "slices": 25,
                     "surface": {"type": "circle", "center": [0.4, 1.6], "radius": 1.5}}
    return d


def _slide_field(path: Path) -> FEPoreField:
    from rift.slide_io import read_deck, read_heads
    deck = read_deck(path)
    ids = sorted(deck.nodes)
    pos = {n: k for k, n in enumerate(ids)}
    xy = np.array([deck.nodes[n] for n in ids], float)
    hh = read_heads(path)                    # node -> (total head, pressure head)
    head = np.array([hh[n][0] for n in ids], float)
    tris = np.array([[pos[i] for i in e[2]] for e in deck.elements if e[1] == "tri3"])
    return FEPoreField(xy, tris, head, 9.81, info={"source": "Slide2 finite-element heads"})


def main(path: Path) -> None:
    ref = read_s01(path)
    circles = [c for c in ref["circles"]
               if all(0 < c["fs"].get(k, 0) < 900 for k in METHODS)]
    m = bm.load(_model())
    ground_brink = m.ground
    ground_slide = copy.copy(m.ground)
    ground_slide.pore_grid = _slide_field(path)
    out = {"source": "Slide2 Groundwater Verification #007 with strength added by the project "
                     "(Rocscience model; re-encoded, not redistributed)",
           "strength": {"c_kpa": 1.0, "phi_deg": 35.0, "unit_weight": 20.0}, "slices": 25,
           "brink_mesh": list(MESH), "circles_compared": len(circles), "cases": {}}
    for case, g in (("slide_pore_pressures", ground_slide), ("brink_seepage", ground_brink)):
        diffs = {k: [] for k in METHODS}
        crit = {}
        for c in circles:
            r, _ = solve_circle(g, Circle(c["xc"], c["yc"], c["r"]), 25, list(METHODS.values()))
            for k, mb in METHODS.items():
                f = r[mb]["factor_of_safety"]
                if f is not None:
                    diffs[k].append(f / c["fs"][k] - 1.0)
        for k, mb in METHODS.items():
            best = min(circles, key=lambda c: c["fs"][k])
            r, _ = solve_circle(g, Circle(best["xc"], best["yc"], best["r"]), 25, [mb])
            crit[k] = {"slide_fs": best["fs"][k], "brink_fs": r[mb]["factor_of_safety"],
                       "status": r[mb]["status"],
                       "circle": [best["xc"], best["yc"], best["r"]]}
            crit[k]["rel_diff"] = (crit[k]["brink_fs"] / best["fs"][k] - 1.0
                                   if crit[k]["brink_fs"] else None)
        out["cases"][case] = {
            "critical": crit,
            "all_circles": {k: {"n": len(v), "mean_abs_rel_diff": float(np.mean(np.abs(v))),
                                "max_abs_rel_diff": float(np.max(np.abs(v))),
                                "mean_rel_diff": float(np.mean(v))}
                            for k, v in diffs.items() if v}}
        print(case)
        for k in METHODS:
            cr, a = crit[k], out["cases"][case]["all_circles"].get(k, {})
            print(f"  {k:7s} critical: Slide {cr['slide_fs']:.4f} brink {cr['brink_fs'] or float('nan'):.4f} "
                  f"({100 * (cr['rel_diff'] or float('nan')):+.2f}%); all {a.get('n')} circles: mean "
                  f"|d| {100 * a.get('mean_abs_rel_diff', float('nan')):.3f}%, max "
                  f"{100 * a.get('max_abs_rel_diff', float('nan')):.3f}%")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    _table(out)


def _table(out: dict) -> None:
    names = {"bishop": "Bishop", "janbu": "Janbu corrected"}
    cases = {"slide_pore_pressures": "Slide's heads", "brink_seepage": "brink's seepage"}
    rows = []
    for case, label in cases.items():
        for k in METHODS:
            cr = out["cases"][case]["critical"][k]
            a = out["cases"][case]["all_circles"][k]
            rows.append(f"{label} & {names[k]} & {cr['slide_fs']:.4f} & {cr['brink_fs']:.4f} & "
                        f"{100 * cr['rel_diff']:+.2f}\\% & {100 * a['mean_rel_diff']:+.3f}\\% & "
                        f"{100 * a['mean_abs_rel_diff']:.3f}\\% & {100 * a['max_abs_rel_diff']:.2f}\\% \\\\")
    tex = ("\\begin{table}[ht]\\centering\\small\n"
           "\\caption{Groundwater \\#007 with strength added ($c'=1$\\,kPa, $\\phi'=35^\\circ$, "
           "$\\gamma=20$\\,kN/m$^3$, 25 slices) against Slide2: the critical circle of each method "
           f"and all {out['circles_compared']} circles of Slide's grid search.  Pore pressures from "
           "Slide's finite-element heads on Slide's mesh or from brink's own seepage solution "
           f"(format 0.5, mesh {out['brink_mesh'][0]} by {out['brink_mesh'][1]}).  "
           "$\\Delta$: brink/Slide $-$ 1.}\\label{tab:seepage-stability}\n"
           "\\begin{tabular}{@{}llrrrrrr@{}}\\toprule\n"
           "Pore pressures & Method & $F$ Slide & $F$ brink & $\\Delta$ & mean $\\Delta$ & "
           "mean $|\\Delta|$ & max $|\\Delta|$ \\\\\n"
           "& & \\multicolumn{3}{c}{critical circle} & \\multicolumn{3}{c}{all circles} \\\\\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    p = Path(__file__).resolve().parent.parent / "report" / "tables" / "seepage_stability_007.tex"
    p.write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
