"""Anchors in brink's own input format (format 0.6): Slide2 Verification
Problem #85 (Duncan & Wright, p. 95, Fig. 6-34) re-encoded, active and
passive support.

The problem's numbers are re-encoded by the brink project from the published
model files (Rocscience's; not redistributed) and converted from Imperial to
SI units (brink's input is SI only; the factor of safety does not depend on
consistent units): a slope from (15, 10) ft up to (25, 30) ft and level to
57 ft, base at 10 ft; one undrained soil, unit weight 98 pcf, c = 350 psf,
phi = 0; one horizontal grouted anchor from (20, 20) ft on the face, 37 ft
long, bonded over its whole length; tensile, plate and bond capacities 9000
lbf and 9000 lbf/ft, spacing 1 ft; 25 slices.  Slide's search for this
problem (Slope Search, random) is not in brink's input, so each model is
analysed on the verification batch's critical circle of each method and
compared with the batch's values on the same circles
(the same engine through Slide's file: the re-encoding must reproduce them)
and with the manual's published values (Tables 85.2 and 85.3; the circles
are the batch's, so this compares the minima).

    python verification/anchors_native.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from brink import analysis, model                     # noqa: E402

FT = 0.3048                       # m
PCF = 0.157087463                 # kN/m3 per lbf/ft3
PSF = 0.0478802589                # kPa per lbf/ft2
LBF = 0.00444822162               # kN per lbf
OUT = Path(__file__).resolve().parent.parent / "results" / "anchors_native.json"
BATCH = Path(__file__).resolve().parent.parent / "results" / "slim" / "batch.json"
#: the manual's values (results/published_by_file.json, #085 circular column)
PUBLISHED = {"active": {"bishop": 1.531, "gle": 1.575, "spencer": 1.884},
             "passive": {"bishop": 1.324, "gle": 1.378, "spencer": 1.872}}
FILES = {"active": "slope stability #085_-_duncan_page095_figure_6-34_act-supp.slim",
         "passive": "slope stability #085_-_duncan_page095_figure_6-34_pas-supp.slim"}


def _pt(x, y):
    return [x * FT, y * FT]


def vp085(application: str, center, radius) -> dict:
    """Problem #85 in brink's format, on one circle (centre and radius in ft)."""
    return {
        "brink": "0.6", "units": "SI",
        "title": f"Slide2 Verification #85, {application} anchor (re-encoded, SI)",
        # the toe lies on the model's base (y = 10 ft); brink needs base_y
        # below every ground point, so the base is 1e-6 m lower (a sliver of
        # soil no circle of this problem reaches)
        "geometry": {"ground_surface": [_pt(15, 10), _pt(25, 30), _pt(57, 30)],
                     "base_y": 10 * FT - 1e-6},
        "materials": {"clay": {"unit_weight": 98 * PCF, "cohesion": 350 * PSF, "friction_angle": 0}},
        "regions": [{"material": "clay",
                     "polygon": [_pt(15, 10), _pt(25, 30), _pt(57, 30), [57 * FT, 10 * FT - 1e-6],
                                 [15 * FT, 10 * FT - 1e-6]]}],
        "supports": [{"type": "anchor", "name": "anchor", "head": _pt(20, 20), "inclination": 0,
                      "length": 37 * FT, "spacing": 1 * FT,
                      "tensile_capacity": 9000 * LBF, "plate_capacity": 9000 * LBF,
                      "bond_strength": 9000 * LBF / FT, "bond_length": 37 * FT,
                      "application": application}],
        "analysis": {"methods": ["bishop", "spencer", "gle"], "slices": 25,
                     "surface": {"type": "circle", "center": _pt(*center), "radius": radius * FT}},
    }


def main() -> None:
    batch = {r["file"]: r for r in json.loads(BATCH.read_text(encoding="utf-8"))}
    rows = []
    for app, fname in FILES.items():
        best = batch[fname]["best"]
        crit = best["critical_by_method"]
        for m in ("bishop", "spencer", "gle"):
            c = crit[m]
            res = analysis.run(model.load(vp085(app, c["center"], c["radius"])))["results"][m]
            sf = (res.get("critical_surface") or {}).get("support_forces") or []
            row = {"application": app, "method": m, "circle_ft": [*c["center"], c["radius"]],
                   "brink_native": res["factor_of_safety"], "status": res["status"],
                   "batch": c["F"], "published": PUBLISHED[app][m],
                   "anchor_force_kN_per_m": sf[0]["force_kN_per_m"] if sf else None}
            row["vs_batch"] = (row["brink_native"] / row["batch"] - 1.0
                               if row["brink_native"] else None)
            row["vs_published"] = (row["brink_native"] / row["published"] - 1.0
                                   if row["brink_native"] else None)
            rows.append(row)
            print(f"{app:7s} {m:7s} native {row['brink_native'] or float('nan'):.6f}  batch "
                  f"{row['batch']:.6f} ({100 * (row['vs_batch'] or float('nan')):+.2e}%)  "
                  f"published {row['published']:.3f} ({100 * (row['vs_published'] or float('nan')):+.2f}%)"
                  f"  anchor {row['anchor_force_kN_per_m']}")
    OUT.write_text(json.dumps({"source": "Slide2 Slope Stability Verification #85 (Rocscience); "
                                         "re-encoded in SI, not redistributed", "rows": rows},
                              indent=1), encoding="utf-8")
    _table(rows)


def _table(rows) -> None:
    name = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE"}
    lines = []
    for r in rows:
        lines.append(f"{r['application']} & {name[r['method']]} & {r['brink_native']:.4f} & "
                     f"{r['batch']:.4f} & {100 * r['vs_batch']:+.1e}\\% & {r['published']:.3f} & "
                     f"{100 * r['vs_published']:+.2f}\\% \\\\")
    tex = ("\\begin{table}[ht]\\centering\\small\n"
           "\\caption{Anchors in brink's own input format: Slide2 Verification \\#85 re-encoded "
           "in SI (\\texttt{verification/anchors\\_native.py}), on the verification batch's "
           "critical circle of each method.  Batch: the same engine through Slide's model file; "
           "published: the manual's Tables 85.2 and 85.3.  $\\Delta$: brink/reference $-$ 1.}"
           "\\label{tab:anchors-native}\n"
           "\\begin{tabular}{@{}llrrrrr@{}}\\toprule\n"
           "Support & Method & $F$ format 0.6 & $F$ batch & $\\Delta$ & $F$ published & "
           "$\\Delta$ \\\\\\midrule\n" + "\n".join(lines) +
           "\n\\bottomrule\\end{tabular}\\end{table}\n")
    (Path(__file__).resolve().parent.parent / "report" / "tables" / "anchors_native.tex").write_text(
        tex, encoding="utf-8")


if __name__ == "__main__":
    main()
