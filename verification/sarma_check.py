"""Sarma verification (Slide2 Slope Stability Verification, Sarma Method).

    python verification/sarma_check.py [--dir <folder with the sarma .slim files>]

For every model whose solved result (.s01 inside the .slim) gives the critical
wedge system, brink's Sarma solver (brink.sarma) is evaluated on exactly
Slide's wedges (base points, boundary top points, interslice strengths) and
compared with Slide's factor of safety, wedge weights and interslice forces.
This checks the equations and the loads; it does not check a search.

The Slide model files are third-party material and are not in the repository;
results go to results/sarma/check.json.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brink import sarma  # noqa: E402
from brink.slim import read_slim  # noqa: E402
from brink.slimmodel import build_ground  # noqa: E402

DEFAULT_DIR = ROOT.parent / "slide_runs" / "2026-12-02" / "sarma"


def read_s01(path: Path) -> dict:
    """Critical surface of a Slide result file: FS, slice boundary points
    (base and top) and the named per-slice data blocks."""
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".s01"))
        text = z.read(name).decode("latin-1")
    lines = text.splitlines()
    out: dict = {"blocks": {}}
    for k, ln in enumerate(lines):
        if ln.startswith("* surface 0 data") and "fs_surface0" not in out:
            # specified surface: FS with the starting slice angles (the
            # per-slice data blocks below belong to these wedges)
            v = lines[k + 1].split()
            out["fs_surface0"] = float(v[5])
        if ln.startswith("* Global Minimum FS"):
            # (xc, yc, r, x1, y1, x2, y2, fs, #slices, name): FS of the
            # wedges in "minimum slice info" (after angle optimisation)
            v = lines[k + 1].split()
            out["fs_global"] = float(v[7])
            out["circle"] = (float(v[0]), float(v[1]), float(v[2]))
        if ln.startswith("* minimum slice info"):
            pts = []
            for ln2 in lines[k + 1:]:
                if ln2.startswith("*"):
                    break
                v = [float(t) for t in ln2.split()]
                # x_base, x_top, y_top, y_base, (y), flag
                pts.append(v)
            out["slices"] = np.array(pts)
        if ln.startswith("* name"):
            nm = lines[k + 1].strip()
            data = []
            j = k + 2
            while j < len(lines) and not lines[j].startswith("* data"):
                j += 1
            for ln2 in lines[j + 1:]:
                if ln2.startswith("*"):
                    break
                try:
                    data.append(float(ln2))
                except ValueError:
                    break
            out["blocks"].setdefault(nm, np.array(data))
    return out


def surface_strengths(model) -> list | None:
    """Per-vertex interslice (c, phi) of the specified surface when it uses
    user values (use_computed_val: 0); None otherwise."""
    for line in model.raw_sections.get("surfaces", []):
        pass
    txt = "\n".join(model.raw_sections.get("surfaces", []))
    m_uc = re.search(r"use_computed_val:\s*(\d)", txt)
    m_c = re.search(r"slice_cohs:\s*\[([^\]]*)\]", txt)
    m_p = re.search(r"slice_phis:\s*\[([^\]]*)\]", txt)
    if m_uc and m_uc.group(1) == "0" and m_c and m_p:
        c = [float(v) for v in m_c.group(1).split(",")]
        p = [float(v) for v in m_p.group(1).split(",")]
        return list(zip(c, p))
    return None


def surface_angles(model) -> list | None:
    """User-defined slice angles of the specified surface (degrees from +x,
    -1 = not fixed), one per surface vertex; None if absent."""
    txt = "\n".join(model.raw_sections.get("surfaces", []))
    m = re.search(r"slice_angles:\s*\[([^\]]*)\]", txt)
    if not m:
        return None
    return [float(v) for v in m.group(1).split(",")]


def tops_from_weights(ground, base, tops, w_slide, fixed):
    """Top points of the free interior boundaries that reproduce Slide's
    wedge weights, solved boundary by boundary from the left (the weight of
    wedge j-1 grows monotonically as the top of boundary j moves right)."""
    from scipy.optimize import brentq
    n = base.shape[0] - 1
    tops = tops.copy()
    S = ground.surface
    for j in range(1, n):
        if fixed[j]:
            continue
        x_lo = tops[j - 1][0] if j > 1 else base[0, 0]
        x_hi = S[-1, 0]

        def f(xt, j=j):
            a1 = np.array([xt, float(ground.y_top(xt))])
            return sarma.wedge_weight(ground, base[j - 1], base[j], tops[j - 1], a1) \
                - w_slide[j - 1]
        xs = np.linspace(x_lo + 1e-6, x_hi - 1e-6, 400)
        vals = []
        for xt in xs:
            try:
                vals.append(f(xt))
            except ValueError:
                vals.append(np.nan)
        vals = np.array(vals)
        k = np.flatnonzero(np.isfinite(vals[:-1]) & np.isfinite(vals[1:])
                           & (np.sign(vals[:-1]) != np.sign(vals[1:])))
        if k.size == 0:
            raise ValueError(f"no top for boundary {j} reproduces Slide's weight")
        xt = brentq(f, xs[k[0]], xs[k[0] + 1], xtol=1e-10)
        tops[j] = (xt, float(ground.y_top(xt)))
    return tops


def key(model, k):
    for lines in model.raw_sections.values():
        for ln in lines:
            m = re.match(rf"\s*{k}:\s*([-\d.eE+]+)", ln)
            if m:
                return float(m.group(1))
    return None


def _solve_on(ground, base, tops, ss):
    wd = sarma.build_wedges(ground, base, tops=tops, side_strength=ss)
    wd_s = wd if ground.slide_sign < 0 else sarma.mirror(wd)   # slide towards -x
    return wd, sarma.solve(wd_s), wd_s


def check_vertical(model, ground, res, rec) -> dict:
    """Sarma (1973), vertical slices (brink.sarma73, default interslice shape
    "uniform"; the paper's eq. 26 as "1973" for comparison), on Slide's
    critical circle:

    * ``slide_slices``: Slide's slice boundaries (minimum slice info), with
      brink's own weights, pore forces and strengths;
    * ``brink_slices``: brink's standard slicing (``lem.build_slices``) of
      the same slip surface (Slide's base polyline).
    """
    from brink import sarma73
    rec["method"] = "Sarma 1973 (vertical slices)"
    rec["slide_fs_global"] = fs = res.get("fs_global")
    sl = res["slices"]
    order = np.argsort(sl[:, 0])
    xb, yb = sl[order, 0], sl[order, 3]
    n = len(xb) - 1
    rec["n_slices"] = n
    rec["interslice_strength"] = "computed average"
    if key(model, "sarma_interslice") == 1:
        rec["status"] = "skipped: user-defined interslice strength with vertical slices not implemented"
        return rec
    # brink's own slicing of Slide's slip surface (the polyline of its slice
    # base points: #009's circle is cut off by the weak layer, so the surface
    # is not the circle there), with brink's standard slicer: n slices,
    # boundaries also at the surface's vertices and material changes.  (Equal
    # widths without that alignment gave #009 -2.0 %, 8 Dec 2026.)
    from brink.geometry import PolylineSurface
    from brink.lem import build_slices
    s = build_slices(ground, PolylineSurface(np.column_stack([xb, yb])), n_slices=n,
                     interval=(xb[0], xb[-1]))
    xe = np.unique(np.r_[s.x_mid - 0.5 * s.b, s.x_mid + 0.5 * s.b])
    xe = xe[(xe >= xb[0] - 1e-9) & (xe <= xb[-1] + 1e-9)]
    for label, xs, ybase in (("slide_slices", xb, yb),
                             ("brink_slices", xe, np.interp(xe, xb, yb))):
        vs = sarma73.build_vertical(ground, xs, ybase)
        for mode in ("uniform", "1973"):
            r = sarma73.solve(vs, mode)
            o = {"brink_fs": r.factor_of_safety, "lambda": r.lam, "status": r.status,
                 "warnings": r.warnings}
            if r.factor_of_safety and fs:
                o["diff_pct"] = 100 * (r.factor_of_safety - fs) / fs
            rec[f"{label}_{mode}"] = o
    if "Slice Weight" in res["blocks"]:
        vs = sarma73.build_vertical(ground, xb, yb)
        W = vs.wd.W[::-1] if vs.wd.mirrored else vs.wd.W
        sw = res["blocks"]["Slice Weight"]
        if len(sw) == n:
            rec["weight_max_abs_diff_kN"] = float(np.max(np.abs(W - sw)))
            rec["weight_sum_rel_diff"] = float(W.sum() / sw.sum() - 1.0)
    return rec


def check(path: Path) -> dict:
    """Two comparisons per file, each on one consistent Slide record:

    * ``global``: the wedges of "minimum slice info" against the
      "Global Minimum FS" (the final, angle-optimised wedges);
    * ``initial``: for a specified surface, the wedges with the starting
      angles (user-defined angles from the input; free boundaries rebuilt
      from Slide's per-wedge weights, which belong to these wedges) against
      the FS of "surface 0 data".
    """
    model = read_slim(str(path))
    ground = build_ground(model)
    res = read_s01(path)
    rec: dict = {"file": path.name}
    if key(model, "slices_type") != 1:
        return check_vertical(model, ground, res, rec)
    sl = res["slices"]
    base = np.column_stack([sl[:, 0], sl[:, 3]])
    tops0 = np.column_stack([sl[:, 1], sl[:, 2]])
    order = np.argsort(base[:, 0])
    base, tops0 = base[order], tops0[order]
    n = base.shape[0] - 1
    ss = None
    per_vertex = surface_strengths(model)
    if per_vertex is not None and len(per_vertex) == n + 1:
        ss = per_vertex
        rec["interslice_strength"] = "per vertex (user)"
    elif key(model, "sarma_interslice") == 1:
        ss = [(key(model, "sarma_cohesion"), key(model, "sarma_phi"))] * (n + 1)
        rec["interslice_strength"] = "user (single value)"
    else:
        rec["interslice_strength"] = "computed average"
    rec["n_wedges"] = n
    ponded = ground.phreatic is not None and bool(np.any(
        ground.y_water(ground.surface[:, 0]) > ground.surface[:, 1] + 1e-9))

    # -- global minimum wedges
    wd, r, wd_s = _solve_on(ground, base, tops0, ss)
    g = {"slide_fs": res.get("fs_global"), "brink_fs": r.factor_of_safety,
         "status": r.status, "warnings": r.warnings}
    if r.factor_of_safety and g["slide_fs"]:
        g["diff_pct"] = 100 * (r.factor_of_safety - g["slide_fs"]) / g["slide_fs"]
        g["kc_closed_form_at_F"] = sarma.kc_closed_form(wd_s, r.factor_of_safety)
    rec["global"] = g

    # -- starting wedges of a specified surface
    sw = res["blocks"].get("Slice Weight")
    if res.get("fs_surface0") is not None:
        ang = surface_angles(model)
        fixed = [False] * (n + 1)
        tops = tops0.copy()
        if ang is not None and len(ang) == n + 1:
            for j in range(1, n):
                if ang[j] >= 0:
                    a = np.radians(ang[j])
                    tops[j] = base[j] + 1000.0 * np.array([np.cos(a), np.sin(a)])
                    fixed[j] = True
        how = "fixed angles from the input; other boundaries as in the slice table"
        wd1 = sarma.build_wedges(ground, base, tops=tops, side_strength=ss)
        if (sw is not None and len(sw) == n and not ponded
                and np.max(np.abs(wd1.W - sw) / np.maximum(sw, 1e-9)) > 1e-4):
            tops = tops_from_weights(ground, base, tops, sw, fixed)
            how = "fixed angles from the input; free boundaries rebuilt from Slide's weights"
        wd1, r1, _ = _solve_on(ground, base, tops, ss)
        s0 = {"slide_fs": res["fs_surface0"], "brink_fs": r1.factor_of_safety,
              "status": r1.status, "warnings": r1.warnings, "boundaries": how}
        if r1.factor_of_safety:
            s0["diff_pct"] = 100 * (r1.factor_of_safety - s0["slide_fs"]) / s0["slide_fs"]
        if sw is not None and len(sw) == n and not ponded:
            s0["weight_max_rel_diff"] = float(np.max(np.abs(wd1.W - sw) / np.maximum(sw, 1e-9)))
        rec["initial"] = s0

    # -- brink's own optimisation of the angles on the same slip surface
    if key(model, "sarma_slice_angle_option") == 0 and n > 1:
        ang = surface_angles(model)
        fixed = [False] * (n + 1)
        if ang is not None and len(ang) == n + 1:
            fixed = [False] + [ang[j] >= 0 for j in range(1, n)] + [False]
        start = sarma.bisector_tops(ground, base)
        for j in range(1, n):
            if fixed[j]:
                a = np.radians(ang[j])
                start[j] = base[j] + 1000.0 * np.array([np.cos(a), np.sin(a)])
        import time
        t0 = time.perf_counter()
        wd_o, r_o, info = sarma.optimise_angles(ground, base, tops=start,
                                                side_strength=ss, fixed=fixed)
        o = {"slide_fs_global": res.get("fs_global"), "brink_fs": r_o.factor_of_safety,
             "status": r_o.status, "warnings": r_o.warnings,
             "fixed_boundaries": int(sum(fixed)), "sweeps": info["sweeps"],
             "evaluations": info["evaluations"], "fs_start": info["history"][0],
             "seconds": round(time.perf_counter() - t0, 1)}
        if r_o.factor_of_safety and res.get("fs_global"):
            o["diff_pct"] = 100 * (r_o.factor_of_safety - res["fs_global"]) / res["fs_global"]
        rec["optimised"] = o
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    a = ap.parse_args()
    out = []
    for p in sorted(Path(a.dir).glob("*.slim")):
        try:
            rec = check(p)
        except Exception as e:  # report, never hide
            rec = {"file": p.name, "status": f"error: {type(e).__name__}: {e}"}
        out.append(rec)
        print(json.dumps(rec))
    d = ROOT / "results" / "sarma"
    d.mkdir(parents=True, exist_ok=True)
    (d / "check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
