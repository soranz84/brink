"""Geotextiles in brink's own input format (format 0.6): Slide2 Verification
Problems #31 (case 1: one geosynthetic, not anchored) and #87 (case 1: 15
geosynthetic layers anchored at the face, force on the bisector) in brink's
format.

The two models are converted by this script from Slide's model files
(Rocscience's; read at run time, not redistributed): ground surface, regions
and materials (Mohr-Coulomb, no water, no loads; asserted) and the
geosynthetics (ends, tensile strength, connection strength, anchorage,
interface friction and adhesion, coverage, active or passive, force
orientation).  Each model is analysed on the verification batch's critical
circle of every method and compared with the batch's value on that circle
(the same engine through Slide's file: the input format must reproduce it)
and with the manual's published value.

    python verification/geotextiles_native.py ["<dir with the .slim files>"]
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from brink import analysis, model                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT.parent / "slide_runs"
OUT = ROOT / "results" / "geotextiles_native.json"
#: the circular geosynthetic problems whose model the format can express
#: (#031-1 cannot: undrained strength rising with depth)
FILES = ["slope stability #087-1 (circular).slim", "slope stability #092-1 (circular).slim",
         "slope stability #094-1 (circular).slim"]
METHODS = {"bishop": "bishop", "spencer": "spencer", "gle": "gle", "janbu": "janbu_corrected"}


def native_from_slim(path: str) -> dict:
    """brink model (format 0.6) of a Slide model with Mohr-Coulomb regions and
    geosynthetics only."""
    from brink.slim import read_slim
    from brink.slimmodel import build_ground
    m = read_slim(path)
    g = build_ground(m)
    # pore water: none (or one water table for every material, Hu = 1)
    assert g.pwp_ratio is None and g.pore_grid is None and g.water_lines is None
    water = None
    if g.phreatic is not None:
        assert g.weight_table is None or g.weight_table is g.phreatic or \
            (g.weight_table.shape == g.phreatic.shape and (g.weight_table == g.phreatic).all())
        water = {"water_table": g.phreatic.tolist(), "unit_weight_water": float(g.gamma_w)}
    assert not g.kh and not g.distributed and g.crack_depth is None and g.crack_line is None
    # Slide's "tension crack for reverse curvature" option is not in the
    # format; it acts only on a circle still below the ground at the end of
    # its lower half, so where it is set (#087, #092, #094) a difference from
    # the batch on the same circle would show it
    if g.reverse_curvature:
        print(f"  note: {Path(path).name} sets Slide's reverse-curvature crack option")
    mats, regions = {}, []
    for r in g.regions:
        mt = r.material
        # constant strength only: undrained strength rising with depth
        # (cu_rate; #031-1, soil4 and soil5) and power curves are not in the
        # format (15 Dec 2026: #031-1 converted without them gave -4.3%)
        assert mt.aniso is None and not mt.cu_rate and mt.power_curve is None and not mt.phi_b, \
            f"material {mt.name}: strength not expressible in brink's format"
        mats[mt.name] = {"unit_weight": mt.gamma, "cohesion": mt.c, "friction_angle": mt.phi}
        if mt.gamma_sat is not None:
            mats[mt.name]["unit_weight_saturated"] = mt.gamma_sat
        regions.append({"material": mt.name, "polygon": r.polygon.tolist()})
    sups = []
    for k, s in enumerate(m.supports()):
        if s.kind == "pile":
            # (piles_native.py) top first; the force direction code must be
            # Slide's 0 (along the slip surface), the only one in the engine
            assert s.pile_direction == 0 and s.pile_mode in ("shear", "efw", "ito_matsui")
            top, bot = (s.head, s.tip) if s.head[1] >= s.tip[1] else (s.tip, s.head)
            p = {"type": "pile", "name": f"pile {k + 1}", "points": [list(top), list(bot)],
                 "spacing": s.spacing, "failure_mode": s.pile_mode,
                 "application": "active" if s.active else "passive"}
            if s.pile_mode == "shear":
                p["shear_capacity"] = s.shear
            else:
                p["force_location"] = s.force_location
                if s.pile_mode == "efw":
                    p.update(equivalent_fluid_unit_weight=s.efw, top_pressure=s.top_pressure)
                else:
                    p["diameter"] = s.pile_diameter
            sups.append(p)
            continue
        assert s.kind == "geotextile" and s.anchorage in ("none", "face", "embedded", "both")
        d = {"type": "geotextile", "name": f"layer {k + 1}",
             "points": [list(s.head), list(s.tip)], "tensile_strength": s.tensile,
             "anchorage": s.anchorage, "adhesion": s.adhesion,
             "interface_friction_angle": s.interface_phi, "coverage": s.coverage,
             "application": "active" if s.active else "passive",
             "force_direction": s.orientation}
        if s.plate != float("inf") and s.anchorage in ("face", "both"):
            d["connection_strength"] = s.plate
        sups.append(d)
    out = {"brink": "0.6", "units": "SI", "title": Path(path).stem + " (converted)",
            "geometry": {"ground_surface": g.surface.tolist(), "base_y": float(g.base_y)},
            "materials": mats, "regions": regions, "supports": sups,
            "analysis": {"methods": ["bishop"], "slices": int(m.slices or 25),
                         "failure_direction": "left_to_right" if g.slide_sign > 0 else "right_to_left",
                         "surface": {"type": "circle", "center": [0, 0], "radius": 1}}}
    if water:
        out["water"] = water
    return out


def _find(fname: str, dirs) -> str:
    """Path of a model file (a .slmd scenario: its virtual name in the
    directory of the real .slmd file, which brink.slim reads)."""
    import re
    real = re.sub(r" \[[^\[\]]+\]\.slmd$", ".slmd", fname)
    for d in dirs:
        hits = glob.glob(str(Path(d) / "**" / real.replace("[", "?").replace("]", "?")), recursive=True)
        if hits:
            return str(Path(hits[0]).parent / fname)
    raise FileNotFoundError(fname)


def compare(files, dirs, out_json: Path, table: Path, caption: str, label: str,
            count_label: str) -> list[dict]:
    """Each file converted to brink's format, on the batch's critical circle
    of every method, against the batch and the published value; writes the
    JSON record and a LaTeX table."""
    batch = {r["file"]: r for r in json.loads((ROOT / "results" / "slim" / "batch.json").read_text())}
    pub = {k: v for k, v in json.loads((ROOT / "results" / "published_by_file.json").read_text()).items()
           if not k.startswith("_")}
    rows = []
    for fname in files:
        base = native_from_slim(_find(fname, dirs))
        best = batch[fname]["best"]
        # a grid search records each method's critical circle; a specified
        # circle has one circle for every method
        crit = best.get("critical_by_method") or {
            k: {"center": best["center"], "radius": best["radius"], "F": best["values"][k]}
            for k in METHODS if best["values"].get(k) == best["values"].get(k)}
        p = pub.get(fname.replace("slope stability ", ""), {})
        for key, m in METHODS.items():
            if key not in crit:
                continue
            c = crit[key]
            mdl = json.loads(json.dumps(base))
            mdl["analysis"]["methods"] = [m]
            mdl["analysis"]["surface"] = {"type": "circle", "center": c["center"], "radius": c["radius"]}
            r = analysis.run(model.load(mdl))["results"][m]
            sf = (r.get("critical_surface") or {}).get("support_forces") or []
            row = {"file": fname, "method": m, "brink_native": r["factor_of_safety"],
                   "status": r["status"], "batch": c["F"], "published": p.get(key),
                   "elements_crossing": len(sf),
                   "forces_kN_per_m": [s["force_kN_per_m"] for s in sf]}
            ok = row["brink_native"] is not None
            row["vs_batch"] = row["brink_native"] / row["batch"] - 1 if ok else None
            row["vs_published"] = (row["brink_native"] / row["published"] - 1
                                   if ok and row["published"] else None)
            rows.append(row)
            vb = 100 * row["vs_batch"] if row["vs_batch"] is not None else float("nan")
            vp = 100 * row["vs_published"] if row["vs_published"] is not None else float("nan")
            print(f"{fname[16:46]:30s} {m:16s} native {row['brink_native'] or float('nan'):.6f} "
                  f"batch {row['batch']:.6f} ({vb:+.1e}%) published {row['published']} ({vp:+.2f}%) "
                  f"crossing {len(sf)} {row['forces_kN_per_m']}")
    out_json.write_text(json.dumps({"source": "Slide2 Slope Stability Verification (Rocscience); "
                                              "converted, not redistributed", "rows": rows},
                                   indent=1), encoding="utf-8")
    name = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE", "janbu_corrected": "Janbu corr."}
    lines = []
    for r in rows:
        pubs = (f"{r['published']:.3f} & {100 * r['vs_published']:+.2f}\\%"
                if r["vs_published"] is not None else "-- & --")
        mod = r["file"][16:].replace("#", "\\#").replace(".slim", "").replace(".slmd", "")
        lines.append(f"{mod} & {name[r['method']]} & {r['elements_crossing']} & "
                     f"{r['brink_native']:.4f} & {r['batch']:.4f} & {100 * r['vs_batch']:+.1e}\\% & "
                     f"{pubs} \\\\")
    tex = ("\\begin{table}[ht]\\centering\\small\n\\caption{" + caption + "}\\label{" + label + "}\n"
           "\\begin{tabular}{@{}llrrrrrr@{}}\\toprule\n"
           f"Model & Method & {count_label} & $F$ format 0.6 & $F$ batch & $\\Delta$ & $F$ published & "
           "$\\Delta$ \\\\\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    table.write_text(tex, encoding="utf-8")
    return rows


def main(d: Path) -> None:
    compare(FILES, [d], OUT, ROOT / "report" / "tables" / "geotextiles_native.tex",
            "Geotextiles in brink's own input format: Slide2 Verification \\#87-1, \\#92-1 and "
            "\\#94-1 converted from Slide's model files "
            "(\\texttt{verification/geotextiles\\_native.py}), on the verification batch's critical "
            "circle of each method; layers: geotextiles crossing that circle.  $\\Delta$: "
            "brink/reference $-$ 1.", "tab:geotextiles-native", "Layers")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR)
