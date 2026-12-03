"""Verification Problem #2 - ACADS 1(b): homogeneous slope with a water-filled
tension crack.

Reproduces Slide Verification Problem #2 (Rocscience, Slide2 Verification
Manual, pp. 24-27): total-stress analysis of a homogeneous slope identical in
geometry to Problem #1 but with c' = 32 kPa, phi' = 10 deg, gamma = 20 kN/m3,
plus a water-filled tension crack.  The crack depth follows the Craig formula
printed in the manual:

    z_c = (2 c / gamma) / sqrt((1 - sin phi) / (1 + sin phi))  =  3.81 m

The 4 m zone shown in the manual's Figure 2.1 is consistent with this.  The
sliding mass is truncated at the crack: the arc terminates where its depth
below the surface equals z_c, a vertical crack continues to the surface, and
the hydrostatic thrust on the water-filled crack face is applied as a point
load on the sliding mass (see slidevibes.lem.truncate_at_crack / crack_loads).

Search: 20 x 20 interval grid of centres (21 x 21 = 441 centres), 11 radii
per centre, 4851 surfaces.  Grid corners: (31,49), (47,49), (31,34), (47,34).

Published results (Table 2.2 of the manual):
    Bishop           1.596   (critical circle: centre (37.562, 43.223), R = 20.228)
    Spencer          1.592
    GLE              1.592
    Janbu Corrected  1.489
plus: reference FoS 1.65 (Giam).

Usage:  python verification/run_vp02.py [--slices 80] [--margin 0.01]
Writes: results/vp02.json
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
from slidevibes.geometry import circle_ground_interval
from slidevibes.gridsearch import GridSpec, grid_search
from slidevibes.lem import (
    build_slices,
    bishop,
    morgenstern_price,
    janbu_corrected,
    janbu_simplified,
    truncate_at_crack,
    crack_loads,
)

# ---------------------------------------------------------------- problem data
SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
C_KPA, PHI_DEG, GAMMA = 32.0, 10.0, 20.0
GRID = dict(x0=31.0, x1=47.0, y0=34.0, y1=49.0, nx=20, ny=20, n_radii=11)
CRACK_DEPTH = (2 * C_KPA / GAMMA) * np.tan(np.radians(45.0 + PHI_DEG / 2.0))
PUBLISHED_CRITICAL = dict(xc=37.562, yc=43.223, R=20.228,
                          x_left=28.782, x_right=53.776)


def make_ground() -> Ground:
    surf = SURFACE
    poly = surf + [(surf[-1][0], BASE_Y), (surf[0][0], BASE_Y)]
    mat = Material("soil", GAMMA, C_KPA, PHI_DEG)
    return Ground(np.array(surf), [Region(mat, np.array(poly))],
                  base_y=BASE_Y, pwp_ratio=0.0,
                  crack_depth=CRACK_DEPTH, crack_water=True)


def _cracked(ground, circle, n_slices):
    iv = circle_ground_interval(ground, circle)
    if iv is None:
        return None, None, None
    iv, crack = truncate_at_crack(ground, circle, iv)
    loads = crack_loads(ground, crack) if crack else None
    sl = build_slices(ground, circle, n_slices=n_slices, interval=iv)
    return sl, loads, crack


def evaluate_at(ground, circle, n_slices, methods):
    sl, loads, _ = _cracked(ground, circle, n_slices)
    out = {"n_slices": None}
    if sl is None:
        return {m: None for m in methods} | out
    out["n_slices"] = sl.n_slices
    f_b = bishop(sl, loads=loads, circle=circle) if "bishop" in methods else None
    if "bishop" in methods:
        out["bishop"] = f_b
    if "spencer" in methods:
        out["spencer"] = morgenstern_price(sl, "constant", f_seed=f_b,
                                           loads=loads, circle=circle)
    if "gle" in methods:
        out["gle"] = morgenstern_price(sl, "half_sine", f_seed=f_b,
                                       loads=loads, circle=circle)
    if "janbu" in methods:
        out["janbu"] = janbu_corrected(sl, circle, loads=loads)[0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", type=int, default=80)
    ap.add_argument("--margin", type=float, default=0.01,
                    help="Bishop FoS margin above the grid minimum for running Spencer/GLE/Janbu")
    ap.add_argument("--out", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "vp02.json")
    args = ap.parse_args()

    ground = make_ground()
    assert ground.slide_sign == -1.0
    spec = GridSpec(**GRID, n_slices=args.slices)

    t0 = time.time()
    search = grid_search(ground, spec, methods=("bishop",), progress=None)
    t_grid = time.time() - t0
    print(f"crack depth z_c = {CRACK_DEPTH:.4f} m")
    print(f"grid pass done: {search.n_attempted} circles attempted, "
          f"{search.n_valid} valid, {t_grid:.1f}s")

    best_b = search.best("bishop")
    best_circle, best_bishop = best_b
    print(f"best Bishop = {best_bishop:.4f} at centre "
          f"({best_circle.center[0]:.3f}, {best_circle.center[1]:.3f}) R = {best_circle.radius:.3f}")

    # local refinement of the critical circle (the grid samples radii coarsely)
    from scipy.optimize import minimize

    def _bishop_of(p):
        xc, yc, R = p
        if R <= 0:
            return 1e6
        c = Circle(float(xc), float(yc), float(R))
        sl, loads, _ = _cracked(ground, c, args.slices)
        if sl is None:
            return 1e6
        v = bishop(sl, loads=loads, circle=c)
        return v if np.isfinite(v) else 1e6

    seed = (*best_circle.center, best_circle.radius)
    res = minimize(_bishop_of, seed, method="Nelder-Mead",
                   options=dict(maxfev=300, xatol=1e-6, fatol=1e-10))
    refined = Circle(*res.x)
    _sl, _ld, _cr = _cracked(ground, refined, args.slices)
    refined_bishop = bishop(_sl, loads=_ld, circle=refined)
    print(f"refined Bishop = {refined_bishop:.5f} at centre "
          f"({refined.xc:.4f}, {refined.yc:.4f}) R = {refined.R:.4f} "
          f"(crack exit x = {_cr.x:.3f}, depth = {_cr.depth:.3f} m)")

    # phase 2: Spencer/GLE/Janbu on circles near the Bishop optimum
    cand = [r for r in search.records if np.isfinite(r.bishop) and r.bishop <= best_bishop + args.margin]
    print(f"evaluating Spencer/GLE/Janbu on {len(cand)} circles within Bishop FoS + {args.margin}")
    t0 = time.time()
    for i, rec in enumerate(cand):
        vals = evaluate_at(ground, Circle(rec.center[0], rec.center[1], rec.radius),
                           args.slices, ("spencer", "gle", "janbu"))
        rec.spencer = vals["spencer"]
        rec.gle = vals["gle"]
        rec.janbu = vals["janbu"]
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(cand)}  ({time.time() - t0:.0f}s)")

    best_s = min(((r, r.spencer) for r in cand if np.isfinite(r.spencer)),
                 key=lambda t: t[1], default=None)
    best_g = min(((r, r.gle) for r in cand if np.isfinite(r.gle)),
                 key=lambda t: t[1], default=None)
    best_j = min(((r, r.janbu) for r in cand if np.isfinite(r.janbu)),
                 key=lambda t: t[1], default=None)

    refined_spencer = morgenstern_price(_sl, "constant", f_seed=refined_bishop,
                                        loads=_ld, circle=refined)
    refined_gle = morgenstern_price(_sl, "half_sine", f_seed=refined_bishop,
                                    loads=_ld, circle=refined)
    refined_janbu, f0_ref, d_ref, L_ref = janbu_corrected(_sl, refined, loads=_ld)
    print(f"refined Spencer = {refined_spencer:.5f}   refined GLE = {refined_gle:.5f}   "
          f"refined Janbu = {refined_janbu:.5f} (f0 = {f0_ref:.4f})")

    # the published critical circle, evaluated with the same discretisation
    pub = Circle(PUBLISHED_CRITICAL["xc"], PUBLISHED_CRITICAL["yc"], PUBLISHED_CRITICAL["R"])
    pub_sl, pub_loads, pub_crack = _cracked(ground, pub, args.slices)
    pub_vals = evaluate_at(ground, pub, args.slices, ("bishop", "spencer", "gle", "janbu"))
    pub_vals["bishop"] = bishop(pub_sl, loads=pub_loads, circle=pub)
    pub_vals["spencer"] = morgenstern_price(pub_sl, "constant", f_seed=pub_vals["bishop"],
                                            loads=pub_loads, circle=pub)
    pub_vals["gle"] = morgenstern_price(pub_sl, "half_sine", f_seed=pub_vals["bishop"],
                                        loads=pub_loads, circle=pub)
    pub_vals["janbu"], f0_pub, d_pub, L_pub = janbu_corrected(pub_sl, pub, loads=pub_loads)
    pub_vals["janbu_simplified"] = janbu_simplified(pub_sl, loads=pub_loads, circle=pub)
    pub_vals["janbu_f0"] = f0_pub
    pub_vals["janbu_d"] = d_pub
    pub_vals["janbu_L"] = L_pub
    pub_vals["crack"] = None if pub_crack is None else {
        "x": pub_crack.x, "y_arc": pub_crack.y_arc, "y_top": pub_crack.y_top,
        "depth": pub_crack.depth,
        "water_u": 0.5 * ground.gamma_w * pub_crack.depth**2,
    }

    # slice-convergence on the grid-best circle
    conv = {}
    for n in (20, 40, 80, 160):
        sl_n, ld_n, _ = _cracked(ground, Circle(best_circle.center[0],
                                                best_circle.center[1],
                                                best_circle.radius), n)
        conv[str(n)] = bishop(sl_n, loads=ld_n, circle=Circle(best_circle.center[0],
                                                              best_circle.center[1],
                                                              best_circle.radius))

    bishop_values = np.array([r.bishop for r in search.records
                              if np.isfinite(r.bishop) and r.bishop < 1e6])
    out = {
        "problem": "Slide Verification Problem #2 (ACADS 1(b))",
        "crack_depth_m": CRACK_DEPTH,
        "grid": GRID | {"n_slices": args.slices},
        "grid_points": len(spec.centers),
        "attempted": search.n_attempted,
        "valid": search.n_valid,
        "grid_seconds": t_grid,
        "best": {
            "bishop": None if best_b is None else {
                "fos": best_bishop,
                "center": list(best_circle.center),
                "radius": best_circle.radius,
            },
            "spencer": None if best_s is None else {
                "fos": best_s[1],
                "center": list(best_s[0].center),
                "radius": best_s[0].radius,
            },
            "gle": None if best_g is None else {
                "fos": best_g[1],
                "center": list(best_g[0].center),
                "radius": best_g[0].radius,
            },
            "janbu": None if best_j is None else {
                "fos": best_j[1],
                "center": list(best_j[0].center),
                "radius": best_j[0].radius,
            },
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
            "spencer": pub_vals.get("spencer"),
            "gle": pub_vals.get("gle"),
            "janbu": pub_vals.get("janbu"),
            "janbu_simplified": pub_vals.get("janbu_simplified"),
            "janbu_f0": pub_vals.get("janbu_f0"),
            "janbu_d": pub_vals.get("janbu_d"),
            "janbu_L": pub_vals.get("janbu_L"),
            "crack": pub_vals.get("crack"),
        },
        "bishop_slice_convergence": conv,
        "bishop_fos_min_median_max": [float(bishop_values.min()),
                                      float(np.median(bishop_values)),
                                      float(bishop_values.max())],
        "published": {"bishop": 1.596, "spencer": 1.592, "gle": 1.592,
                      "janbu_corrected": 1.489, "reference_fos_giam": 1.65},
        "all_bishop": [round(float(v), 6) for v in bishop_values],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")
    print(f"Bishop min = {best_bishop:.4f}")
    if best_s:
        print(f"Spencer best = {best_s[1]:.4f} at {best_s[0].center} R={best_s[0].radius:.3f}")
    if best_g:
        print(f"GLE     best = {best_g[1]:.4f} at {best_g[0].center} R={best_g[0].radius:.3f}")
    if best_j:
        print(f"Janbu   best = {best_j[1]:.4f} at {best_j[0].center} R={best_j[0].radius:.3f}")
    print(f"Published circle: Bishop={pub_vals['bishop']:.4f} Spencer={pub_vals['spencer']:.4f} "
          f"GLE={pub_vals['gle']:.4f} Janbu={pub_vals['janbu']:.4f} (f0={pub_vals['janbu_f0']:.4f})")


if __name__ == "__main__":
    main()
