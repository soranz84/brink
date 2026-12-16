"""Sarma's method (non-vertical slices) in brink's own input format (format
0.6, method 'sarma'): Slide2 Slope Stability Verification, Sarma problems
#1-#7, converted from Slide's model files (Rocscience's; read at run time,
not redistributed) and analysed

* on Slide's own critical wedges: the slip surface through Slide's wedge
  base points, every boundary at the inclination of Slide's boundary
  ('boundary_angles' given), against Slide's factor of safety and against
  verification/sarma_check.py (the engine on the same wedges);
* with brink's own optimisation of the boundary angles where Slide optimised
  them ('optimize_angles'; Slide's fixed angles kept fixed), against
  sarma_check.py's optimisation and Slide's optimised factor of safety.

#8 and #9 use vertical slices (Sarma 1973), which the format does not have.

    python verification/sarma_native.py [--dir <folder with the sarma .slim files>]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from brink import analysis, model                                  # noqa: E402
from brink.slim import read_slim                                    # noqa: E402
from verification.geotextiles_native import ROOT, native_from_slim  # noqa: E402
from verification.sarma_check import (DEFAULT_DIR, key, read_s01,   # noqa: E402
                                      surface_angles, surface_strengths)


def native(path: Path) -> tuple[dict, dict, dict] | None:
    """(model with Slide's wedges, model with optimisation or None, Slide's
    record) of one Sarma file; None for vertical slices."""
    m = read_slim(str(path))
    if key(m, "slices_type") != 1:
        return None
    res = read_s01(path)
    d = native_from_slim(str(path))
    L = float(d.pop("_length_scale"))
    # a model whose lower boundary is not level (#003): the format's base is
    # the level base_y, so the strip between the lower boundary and base_y is
    # filled with the material just above the boundary.  It lies below every
    # wedge and does not enter the result (the wedges are given).
    from brink.slimmodel import build_ground
    g = build_ground(m)
    if g.bottom is not None and np.ptp(g.bottom[:, 1]) > 1e-9:
        B = np.asarray(g.bottom, float)
        mid = B[np.argmax(np.diff(B[:, 0]))] + [0.5 * np.max(np.diff(B[:, 0])), 0.0]
        k = int(g.material_at(np.array([mid[0]]), np.array([np.interp(mid[0], B[:, 0], B[:, 1]) + 1e-3]))[0])
        # right to left along the boundary, then the base from left to right
        fill = np.vstack([B[::-1], [[B[0, 0], g.base_y], [B[-1, 0], g.base_y]]])
        d["regions"].append({"material": g.regions[k].material.name, "polygon": (fill * L).tolist()})
    S = 1.0 if L == 1.0 else 0.047880258980
    sl = res["slices"]
    order = np.argsort(sl[:, 0])
    base = np.column_stack([sl[order, 0], sl[order, 3]]) * L
    tops = np.column_stack([sl[order, 1], sl[order, 2]]) * L
    n = base.shape[0] - 1
    pv = surface_strengths(m)
    if pv is not None and len(pv) == n + 1:
        st = [[c * S, p] for c, p in pv]
    elif key(m, "sarma_interslice") == 1:
        st = {"cohesion": key(m, "sarma_cohesion") * S, "friction_angle": key(m, "sarma_phi")}
    else:
        st = "average"
    ang = [float(np.degrees(np.arctan2(*(tops[j] - base[j])[::-1]))) for j in range(1, n)]
    d["analysis"] = {"methods": ["sarma"], "failure_direction": d["analysis"]["failure_direction"],
                     "surface": {"type": "polyline", "points": base.tolist()},
                     "sarma": {"boundary_angles": ang, "interslice_strength": st}}
    opt = None
    if key(m, "sarma_slice_angle_option") == 0 and n > 1:
        ua = surface_angles(m)
        fixed = ([ua[j] if ua[j] >= 0 else None for j in range(1, n)]
                 if ua is not None and len(ua) == n + 1 else [None] * (n - 1))
        opt = json.loads(json.dumps(d))
        opt["analysis"]["sarma"] = {"boundary_angles": fixed, "optimize_angles": True,
                                    "interslice_strength": st}
    return d, opt, res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    args = ap.parse_args()
    chk = {r["file"]: r for r in json.loads((ROOT / "results" / "sarma" / "check.json").read_text())}
    rows = []
    for p in sorted(Path(args.dir).glob("*.slim")):
        conv = native(p)
        if conv is None:
            continue
        d, opt, res = conv
        c = chk.get(p.name, {})
        for label, mdl, slide, eng in (
                ("Slide's wedges", d, res.get("fs_global"), (c.get("global") or {}).get("brink_fs")),
                ("optimised", opt, res.get("fs_global"), (c.get("optimised") or {}).get("brink_fs"))):
            if mdl is None:
                continue
            r = analysis.run(model.load(mdl))["results"]["sarma"]
            f = r["factor_of_safety"]
            row = {"file": p.name, "wedges": label, "brink_native": f, "status": r["status"],
                   "engine": eng, "slide": slide, "warnings": r["warnings"],
                   "vs_engine": (f / eng - 1) if f and eng else None,
                   "vs_slide": (f / slide - 1) if f and slide else None}
            rows.append(row)
            print(f"{p.name[16:40]:24s} {label:15s} native {f} engine {eng} slide {slide} "
                  f"({row['vs_engine']}, {row['vs_slide']}) {r['status']}")
    (ROOT / "results" / "sarma_native.json").write_text(json.dumps(
        {"source": "Slide2 Sarma verification models (Rocscience); converted, not redistributed",
         "rows": rows}, indent=1), encoding="utf-8")
    lines = []
    for r in rows:
        mod = r["file"].replace("slope stability sarma ", "").replace(".slim", "").replace("#", "\\#")
        f = f"{r['brink_native']:.5f}" if r["brink_native"] else "--"
        ve = f"{100 * r['vs_engine']:+.1e}\\%" if r["vs_engine"] is not None else "--"
        vs = f"{100 * r['vs_slide']:+.3f}\\%" if r["vs_slide"] is not None else "--"
        lines.append(f"{mod} & {r['wedges']} & {f} & {r['engine'] or float('nan'):.5f} & {ve} & "
                     f"{r['slide']:.5f} & {vs} \\\\")
    tex = ("\\begin{table}[ht]\\centering\\small\n\\caption{Sarma's method (non-vertical slices) in "
           "brink's own input format: Slide2 Sarma verification models \\#1 to \\#7 converted from "
           "Slide's model files (\\texttt{verification/sarma\\_native.py}).  Slide's wedges: the "
           "boundaries of Slide's critical wedge system given as angles; optimised: brink's own "
           "search of the boundary angles (Slide's fixed angles kept).  Engine: "
           "\\texttt{verification/sarma\\_check.py} on the same wedges or with the same search.  "
           "$\\Delta$: brink/reference $-$ 1.}\\label{tab:sarma-native}\n"
           "\\begin{tabular}{@{}llrrrrr@{}}\\toprule\n"
           "Model & Wedges & $F$ format 0.6 & $F$ engine & $\\Delta$ & $F$ Slide & $\\Delta$ "
           "\\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (ROOT / "report" / "tables" / "sarma_native.tex").write_text(tex, encoding="utf-8")


if __name__ == "__main__":
    main()
