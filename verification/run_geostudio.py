"""Compare brink with SLOPE/W on the GeoStudio example files.

Every SLOPE/W analysis of every ``.gsz`` file in the directory is converted
to a brink model (:mod:`brink.gsz`); brink then analyses GeoStudio's critical
slip surface with the same method, so the comparison isolates the factor of
safety from the search.  Analyses brink cannot express are listed with the
reasons.

The ``.gsz`` files are Seequent's material and are not part of the
repository; only the derived numbers are written, cited by file and analysis.

    python verification/run_geostudio.py ["<dir with .gsz files>"]
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np                            # noqa: E402

import brink.api as api                       # noqa: E402
from brink import gsz                          # noqa: E402

DEFAULT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "SLOPEW Examples")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "geostudio", "compare.json")


def _run_on_edges(model: dict, edges: list[float]) -> dict:
    """``api.run`` with the slice edges of a surface spanning exactly
    [edges[0], edges[-1]] replaced by ``edges`` (GeoStudio's).  Verification
    only: it patches brink.lem for the duration of the call."""
    from brink import lem
    orig = lem._edges_with_breaks
    lo, hi = edges[0], edges[-1]

    def patched(x0, x1, n_slices, breaks, *a):
        if abs(x0 - lo) <= 1e-6 and abs(x1 - hi) <= 1e-6:
            return np.array([x0] + edges[1:-1] + [x1])
        return orig(x0, x1, n_slices, breaks, *a)

    lem._edges_with_breaks = patched
    try:
        return api.run(model)
    finally:
        lem._edges_with_breaks = orig


def main(d: str) -> None:
    rows = []
    for path in sorted(glob.glob(os.path.join(d, "*.gsz"))):
        fname = os.path.basename(path)
        try:
            title, analyses = gsz.read(path)
        except Exception as ex:               # a file the reader cannot parse
            rows.append({"file": fname, "analysis": None, "status": "read_error",
                         "reasons": [repr(ex)]})
            continue
        for an in analyses:
            if an.kind != "SLOPE/W":
                continue
            c = an.critical
            row = {"file": fname, "analysis": an.name, "method": an.method,
                   "geostudio_fos": c.fos if c else None,
                   "geostudio_lambda": c.lam if c else None,
                   "surface": None if c is None else ("circle" if c.circular else "polyline")}
            try:
                model = gsz.to_model(an)
            except gsz.UnsupportedGsz as ex:
                row.update(status="unsupported", reasons=ex.reasons)
                rows.append(row)
                print(f"{fname[:40]:40s} {an.name[:34]:34s} unsupported: {ex.reasons[0][:70]}")
                continue
            if c.truncated:
                row["surface"] = "circle ended at the exit point (as polyline)"
            try:
                row["input_check"] = gsz.input_check(model, c)
            except Exception as ex:
                row["input_check"] = {"error": repr(ex)}
            t0 = time.time()
            res = api.run(model)
            row["elapsed_s"] = round(time.time() - t0, 2)
            if res.get("status") == "invalid_input":
                row.update(status="invalid_input", reasons=[i["what"] if "what" in i else str(i)
                                                            for i in res["issues"]])
                rows.append(row)
                print(f"{fname[:40]:40s} {an.name[:34]:34s} invalid: {row['reasons'][0][:70]}")
                continue
            m = model["analysis"]["methods"][0]
            r = res["results"][m]
            # the same surface again on GeoStudio's own slice edges, so that
            # the slice layout is the same in both programs
            edges = sorted({round(x, 9) for col in c.columns for x in (col["XLeft"], col["XRight"])})
            same = _run_on_edges(model, edges)
            row["brink_fos_same_slices"] = same["results"][m]["factor_of_safety"]
            if row["brink_fos_same_slices"]:
                row["rel_diff_same_slices"] = row["brink_fos_same_slices"] / c.fos - 1.0
            row.update(status=r["status"], brink_method=m, brink_fos=r["factor_of_safety"],
                       slices=model["analysis"]["slices"], warnings=r["warnings"])
            eq = r.get("equilibrium_curves")
            if eq:
                row["brink_lambda"] = eq["lambda"]
            if r["factor_of_safety"] and c:
                row["rel_diff"] = r["factor_of_safety"] / c.fos - 1.0
            f = gsz.interslice_function_check(c) if c else None
            if f:
                row["geostudio_interslice_function"] = f
            rows.append(row)
            ic = row["input_check"]
            # the converted model must reproduce GeoStudio's slice inputs:
            # pore pressure within 0.5 kPa, ground within 1 mm, no suction,
            # surcharge force on every slice within 0.01 kN/m
            row["input_ok"] = (ic.get("max_pore_pressure_diff_kpa", 1e9) <= 0.5
                               and ic.get("max_ground_diff_m", 1e9) <= 1e-3
                               and ic.get("max_suction_strength_kpa", 1e9) == 0.0
                               and ic.get("max_surcharge_force_diff_kn_per_m", 1e9) <= 0.01)
            print(("   " if row["input_ok"] else "!! ") +f"{fname[:40]:40s} {an.name[:34]:34s} {m:9s} GS {c.fos:.4f} brink "
                  f"{(r['factor_of_safety'] or float('nan')):.4f} "
                  f"({100 * row.get('rel_diff', float('nan')):+.2f}%) same slices "
                  f"{100 * row.get('rel_diff_same_slices', float('nan')):+.4f}%  du "
                  f"{ic.get('max_pore_pressure_diff_kpa', float('nan')):.3f}/"
                  f"{ic.get('max_pore_pressure_kpa', float('nan')):.1f} kPa dy "
                  f"{ic.get('max_ground_diff_m', float('nan')):.4f} m dq "
                  f"{ic.get('max_surcharge_force_diff_kn_per_m', float('nan')):.4f} kN/m")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump({"source": "GeoStudio 2023.1 SLOPE/W example files (Seequent); not redistributed",
                   "rows": rows}, fh, indent=1)
    n = sum(1 for r in rows if "brink_fos" in r)
    print(f"\n{len(rows)} SLOPE/W analyses, {n} compared; written to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR)
