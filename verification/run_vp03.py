"""Verification Problem #3 - ACADS 1(c): non-homogeneous three-layer slope.

Reproduces Slide Verification Problem #3 (Rocscience, Slide2 Verification
Manual, pp. 28-31): a three-layer slope analysed in total stress, no pore
pressure, circular slip surfaces.

Published results (Table 3.2 of the manual)
    Bishop           1.405
    Spencer          1.375
    GLE              1.374
    Janbu Corrected  1.357
Critical circle (Figure 3.2): centre (34.121, 43.254), R = 18.781 m,
entry (29.702, 25.000), exit (50.991, 35.000).
Mean Bishop (16 programs) = 1.406; mean of 31 programs = 1.381.
The manual's "reference factor of safety = 1.65 [Giam]" note on this problem
is a misprint carried over from Problem #2; see report VRP-03 Sec. 2.3.

Provenance of the geometry
--------------------------
The exterior boundary is tabulated in the manual's figure; the two *interior*
material boundaries are drawn but NOT labelled with coordinates.  The
coordinates used here are the ones published for this same ACADS 1(c) problem
by two independent sources that tabulate them:

  upper material line: (30,25) -> (40,27) -> (50,29) -> (54,31) -> (70,31)
  lower material line: (30,25) -> (40,27) -> (52,24) -> (70,24)

They are consistent with pixel measurements taken from the manual's
Figure 3.1 (agreement within the line thickness, ~0.05 m).  This is recorded
in the report as an assumption, not as a value read from the manual.

Search: the manual states a 20 x 20 interval grid (21 x 21 = 441 centres) with
11 radii per centre = 4851 surfaces, but does not publish the grid corners for
this problem (unlike Problems #1 and #2).  The box used here --
x in [25, 50], y in [35, 60] -- is the one documented for this problem in the
open-source OGR Slip2D verification suite.  Because the grid box is an
assumption, the primary comparison is made on the published critical circle,
where no search is involved.

Usage:  python verification/run_vp03.py [--slices 80] [--margin 0.01]
Writes: results/vp03.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidevibes import Circle, Ground, Material, Region
from slidevibes.gridsearch import GridSpec, grid_search
from slidevibes.lem import (
    bishop,
    build_slices,
    fellenius,
    janbu_corrected,
    janbu_simplified,
    morgenstern_price,
)

# ---------------------------------------------------------------- problem data
SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
GRID = dict(x0=25.0, x1=50.0, y0=35.0, y1=60.0, nx=20, ny=20, n_radii=11)
PUBLISHED_CRITICAL = dict(xc=34.121, yc=43.254, R=18.781,
                          x_left=29.702, x_right=50.991)

UPPER_LINE = [(30.0, 25.0), (40.0, 27.0), (50.0, 29.0), (54.0, 31.0), (70.0, 31.0)]
LOWER_LINE = [(30.0, 25.0), (40.0, 27.0), (52.0, 24.0), (70.0, 24.0)]

SOIL1 = Material("soil1", 19.5, 0.0, 38.0)   # upper
SOIL2 = Material("soil2", 19.5, 5.3, 23.0)   # middle
SOIL3 = Material("soil3", 19.5, 7.2, 20.0)   # lower


def make_ground() -> Ground:
    """Three material regions built from the two published interior lines."""
    # Soil 1: between the ground surface and the upper material line.
    # Walk the ground surface left->right, then the upper line right->left,
    # so the closing edge runs along the left flat at y = 25.
    soil1_poly = ([(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0), (70.0, 31.0)]
                  + list(reversed(UPPER_LINE[1:])))            # (54,31),(50,29),(40,27),(30,25)
    # Soil 2: between the two lines
    soil2_poly = (list(UPPER_LINE)                              # (30,25) ... (70,31)
                  + [(70.0, 24.0)] + list(reversed(LOWER_LINE[:-1])))  # (52,24), (40,27)
    # Soil 3: below the lower line, down to the base
    soil3_poly = (list(LOWER_LINE)
                  + [(70.0, BASE_Y), (20.0, BASE_Y), (20.0, 25.0)])
    return Ground(
        np.array(SURFACE),
        [
            Region(SOIL2, np.array(soil2_poly)),   # most specific first
            Region(SOIL1, np.array(soil1_poly)),
            Region(SOIL3, np.array(soil3_poly)),
        ],
        base_y=BASE_Y,
        pwp_ratio=0.0,
    )


def evaluate_at(ground, circle, n_slices, methods):
    sl = build_slices(ground, circle, n_slices=n_slices)
    out = {"n_slices": None}
    if sl is None:
        return {m: None for m in methods} | out
    out["n_slices"] = sl.n_slices
    f_b = bishop(sl) if "bishop" in methods else None
    if "bishop" in methods:
        out["bishop"] = f_b
    if "fellenius" in methods:
        out["fellenius"] = fellenius(sl)
    if "spencer" in methods:
        out["spencer"] = morgenstern_price(sl, "constant", f_seed=f_b)
    if "gle" in methods:
        out["gle"] = morgenstern_price(sl, "half_sine", f_seed=f_b)
    if "janbu" in methods:
        out["janbu"] = janbu_corrected(sl, circle)[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", type=int, default=80)
    ap.add_argument("--margin", type=float, default=0.01,
                    help="Bishop FoS margin above the grid minimum for running Spencer/GLE/Janbu")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "vp03.json")
    args = ap.parse_args()

    ground = make_ground()
    assert ground.slide_sign == -1.0

    # --- material assignment sanity check
    # surface elevations at these x: 30 m at x=40, 35 m at x=60
    probes = {
        "soil1_crest": (60.0, 33.0, "soil1"),   # above the upper line (31)
        "soil2_mid": (60.0, 28.0, "soil2"),     # between 24 and 31
        "soil3_deep": (40.0, 22.0, "soil3"),    # below the lower line (27)
        "soil1_face": (40.0, 29.5, "soil1"),    # on the face, above 27
        "soil3_left": (25.0, 22.0, "soil3"),    # left of the lines' toe
    }
    for name, (x, y, expect) in probes.items():
        idx = int(ground.material_at(np.array([x]), np.array([y]))[0])
        assert ground.regions[idx].material.name == expect, (name, ground.regions[idx].material.name)

    spec = GridSpec(**GRID, n_slices=args.slices)
    t0 = time.time()
    search = grid_search(ground, spec, methods=("bishop",), progress=None)
    t_grid = time.time() - t0
    print(f"grid pass: {search.n_attempted} attempted, {search.n_valid} valid, "
          f"{search.n_slivers} rejected as slivers, {t_grid:.1f}s")

    best_b = search.best("bishop")
    best_circle, best_bishop = best_b
    print(f"best Bishop = {best_bishop:.4f} at centre "
          f"({best_circle.center[0]:.3f}, {best_circle.center[1]:.3f}) R = {best_circle.radius:.3f}")

    # local refinement
    from scipy.optimize import minimize

    def _bishop_of(p):
        xc, yc, R = p
        if R <= 0:
            return 1e6
        sl = build_slices(ground, Circle(float(xc), float(yc), float(R)), n_slices=args.slices)
        if sl is None:
            return 1e6
        v = bishop(sl)
        return v if np.isfinite(v) else 1e6

    res = minimize(_bishop_of, (*best_circle.center, best_circle.radius), method="Nelder-Mead",
                   options=dict(maxfev=400, xatol=1e-6, fatol=1e-10))
    refined = Circle(*res.x)
    refined_sl = build_slices(ground, refined, n_slices=args.slices)
    refined_bishop = bishop(refined_sl)
    refined_spencer = morgenstern_price(refined_sl, "constant", f_seed=refined_bishop)
    refined_gle = morgenstern_price(refined_sl, "half_sine", f_seed=refined_bishop)
    refined_janbu, f0_ref, d_ref, L_ref = janbu_corrected(refined_sl, refined)
    print(f"refined Bishop = {refined_bishop:.5f} at ({refined.xc:.4f}, {refined.yc:.4f}) "
          f"R = {refined.R:.4f}")
    print(f"refined Spencer = {refined_spencer:.5f}  GLE = {refined_gle:.5f}  "
          f"Janbu = {refined_janbu:.5f}")

    # phase 2 on near-critical circles
    cand = [r for r in search.records if np.isfinite(r.bishop) and r.bishop <= best_bishop + args.margin]
    print(f"phase 2: {len(cand)} circles within Bishop + {args.margin}")
    t0 = time.time()
    for i, rec in enumerate(cand):
        vals = evaluate_at(ground, Circle(rec.center[0], rec.center[1], rec.radius),
                           args.slices, ("spencer", "gle", "janbu"))
        rec.spencer, rec.gle, rec.janbu = vals["spencer"], vals["gle"], vals["janbu"]
    best_s = min(((r, r.spencer) for r in cand if np.isfinite(r.spencer)), key=lambda t: t[1], default=None)
    best_g = min(((r, r.gle) for r in cand if np.isfinite(r.gle)), key=lambda t: t[1], default=None)
    best_j = min(((r, r.janbu) for r in cand if np.isfinite(r.janbu)), key=lambda t: t[1], default=None)
    print(f"  phase 2 done ({time.time() - t0:.0f}s)")

    # the published critical circle
    pub = Circle(PUBLISHED_CRITICAL["xc"], PUBLISHED_CRITICAL["yc"], PUBLISHED_CRITICAL["R"])
    pub_sl = build_slices(ground, pub, n_slices=args.slices)
    pub_vals = evaluate_at(ground, pub, args.slices, ("bishop", "fellenius", "spencer", "gle", "janbu"))
    pub_vals["janbu_simplified"], f0_pub, d_pub, L_pub = janbu_simplified(pub_sl), None, None, None
    _, f0_pub, d_pub, L_pub = janbu_corrected(pub_sl, pub)
    pub_vals["janbu_f0"], pub_vals["janbu_d"], pub_vals["janbu_L"] = f0_pub, d_pub, L_pub
    print(f"published circle: Bishop={pub_vals['bishop']:.4f} Spencer={pub_vals['spencer']:.4f} "
          f"GLE={pub_vals['gle']:.4f} Janbu={pub_vals['janbu']:.4f} (f0={f0_pub:.4f})")

    # material participation along the published critical arc
    if pub_sl is not None:
        idx = ground.material_at(pub_sl.x_mid, pub_sl.y_base)
        names = [ground.regions[i].material.name for i in idx]
        counts = {n: names.count(n) for n in set(names)}
    else:
        counts = {}

    conv = {}
    for n in (20, 40, 80, 160):
        v = evaluate_at(ground, Circle(best_circle.center[0], best_circle.center[1],
                                       best_circle.radius), n, ("bishop",))
        conv[str(n)] = v["bishop"]

    bvals = np.array([r.bishop for r in search.records if np.isfinite(r.bishop) and r.bishop < 1e6])
    out = {
        "problem": "Slide Verification Problem #3 (ACADS 1(c))",
        "geometry_note": "interior boundaries from published ACADS 1(c) tabulations; not labelled in the manual figure",
        "grid": GRID | {"n_slices": args.slices},
        "grid_note": "grid box not published in the manual; value taken from the OGR Slip2D suite",
        "grid_points": len(spec.centers),
        "attempted": search.n_attempted,
        "valid": search.n_valid,
        "rejected_slivers": search.n_slivers,
        "grid_seconds": t_grid,
        "best": {
            k: None if v is None else {
                "fos": v[1], "center": list(v[0].center), "radius": v[0].radius,
            }
            for k, v in (("bishop", best_b), ("spencer", best_s),
                         ("gle", best_g), ("janbu", best_j))
        },
        "refined": {
            "center": [refined.xc, refined.yc],
            "radius": refined.R,
            "bishop": refined_bishop,
            "spencer": refined_spencer,
            "gle": refined_gle,
            "janbu": refined_janbu,
        },
        "published_circle": {
            "circle": PUBLISHED_CRITICAL,
            "bishop": pub_vals.get("bishop"),
            "fellenius": pub_vals.get("fellenius"),
            "spencer": pub_vals.get("spencer"),
            "gle": pub_vals.get("gle"),
            "janbu": pub_vals.get("janbu"),
            "janbu_simplified": pub_vals.get("janbu_simplified"),
            "janbu_f0": pub_vals.get("janbu_f0"),
            "janbu_d": pub_vals.get("janbu_d"),
            "janbu_L": pub_vals.get("janbu_L"),
            "slice_materials": counts,
        },
        "bishop_slice_convergence": conv,
        "bishop_fos_min_median_max": [float(bvals.min()), float(np.median(bvals)), float(bvals.max())],
        "published": {"bishop": 1.405, "spencer": 1.375, "gle": 1.374,
                      "janbu_corrected": 1.357,
                      "mean_bishop_16_samples": 1.406,
                      "mean_fos_31_samples": 1.381},
        "all_bishop": [round(float(v), 6) for v in bvals],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
