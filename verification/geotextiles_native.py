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

import numpy as np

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
    # units: an imperial model (ft, psf, pcf) is converted to SI; F does not
    # depend on a consistent change of units.  Only without supports (their
    # forces would need their own conversions).
    L, S = (1.0, 1.0) if m.metric else (0.3048, 0.047880258980)   # ft -> m, psf -> kPa
    G = S / L                                                       # pcf -> kN/m3
    if not m.metric:
        assert not m.supports(), "imperial model with supports: not converted"

    def pts(P):
        return (np.asarray(P, float) * L).tolist()
    # pore water: none (or one water table for every material, Hu = 1)
    assert g.pwp_ratio is None and g.pore_grid is None and g.water_lines is None
    water = None
    if g.phreatic is not None:
        assert g.weight_table is None or g.weight_table is g.phreatic or \
            (g.weight_table.shape == g.phreatic.shape and (g.weight_table == g.phreatic).all())
        water = {"water_table": pts(g.phreatic), "unit_weight_water": float(g.gamma_w) * G}
    assert not g.kh and not g.distributed
    crack = None
    if g.crack_depth is not None or g.crack_line is not None:
        # (format 0.6 tension_crack) the zone's depth or bottom line, and its water
        lv = g.crack_water_level
        wat = ("full" if g.crack_water else "dry") if lv is None else \
            "pore_pressure" if lv[0] == "intersect" else \
            {"fraction": float(lv[1])} if lv[0] == "fraction" else \
            {"depth": float(lv[1]) * L} if lv[0] == "depth" else {"level": pts(lv[1])}
        crack = ({"depth": float(g.crack_depth) * L} if g.crack_line is None
                 else {"line": pts(g.crack_line)})
        crack["water"] = wat
        if wat != "dry":
            crack["unit_weight_water"] = float(g.gamma_w) * G
    # Slide's "tension crack for reverse curvature" option is not in the
    # format; it acts only on a circle still below the ground at the end of
    # its lower half, so where it is set (#087, #092, #094) a difference from
    # the batch on the same circle would show it
    if g.reverse_curvature:
        print(f"  note: {Path(path).name} sets Slide's reverse-curvature crack option")
    mats, regions = {}, []
    for r in g.regions:
        mt = r.material
        # power curves are not in the format; a cohesion rising with depth
        # (cu_rate) is since 16 Dec 2026 ('cohesion_profile'; until then
        # #031-1 could not be converted: without it, -4.3%)
        assert mt.aniso is None and mt.power_curve is None and not mt.phi_b, \
            f"material {mt.name}: strength not expressible in brink's format"
        mats[mt.name] = {"unit_weight": mt.gamma * G, "cohesion": mt.c * S, "friction_angle": mt.phi}
        if mt.cu_rate:
            mats[mt.name]["cohesion_profile"] = {"rate": mt.cu_rate * S / L}
            if mt.cu_datum is not None:
                mats[mt.name]["cohesion_profile"]["datum"] = mt.cu_datum * L
        if mt.gamma_sat is not None:
            mats[mt.name]["unit_weight_saturated"] = mt.gamma_sat * G
        regions.append({"material": mt.name, "polygon": pts(r.polygon)})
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
    # a ground surface reaching the model's base: the format needs the base
    # below every ground point, so it is lowered by 1e-6 m (as for #085)
    base = float(g.base_y) * L
    if float(g.surface[:, 1].min()) * L <= base:
        base -= 1e-6
    out = {"brink": "0.6", "units": "SI", "title": Path(path).stem + " (converted)",
            "geometry": {"ground_surface": pts(g.surface), "base_y": base},
            "materials": mats, "regions": regions, "supports": sups,
            "analysis": {"methods": ["bishop"], "slices": int(m.slices or 25),
                         "failure_direction": "left_to_right" if g.slide_sign > 0 else "right_to_left",
                         "surface": {"type": "circle", "center": [0, 0], "radius": 1}}}
    if water:
        out["water"] = water
    if crack:
        out["tension_crack"] = crack
    # (not part of the model: compare() scales the batch's circles with it)
    out["_length_scale"] = L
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
            count_label: str, convert=None, methods=None, count=None) -> list[dict]:
    """Each file converted to brink's format (``convert``, default
    :func:`native_from_slim`), on the batch's critical circle of every
    method (``methods``: batch key -> brink method, default METHODS),
    against the batch and the published value; writes the JSON record and a
    LaTeX table.  ``count(result)``: the table's count column (default: the
    supports crossing the circle)."""
    convert = convert or native_from_slim
    methods = methods or METHODS
    batch = {r["file"]: r for r in json.loads((ROOT / "results" / "slim" / "batch.json").read_text())}
    pub = {k: v for k, v in json.loads((ROOT / "results" / "published_by_file.json").read_text()).items()
           if not k.startswith("_")}
    rows = []
    for fname in files:
        base = convert(_find(fname, dirs))
        Ls = float(base.pop("_length_scale", 1.0))       # file units -> m
        best = batch[fname]["best"]
        # a grid search records each method's critical circle; a specified
        # circle has one circle for every method
        crit = best.get("critical_by_method") or {
            k: {"center": best["center"], "radius": best["radius"], "F": best["values"][k]}
            for k in methods if isinstance(best["values"].get(k), float)
            and best["values"][k] == best["values"][k]}
        p = pub.get(fname.replace("slope stability ", ""), {})
        for key, m in methods.items():
            if key not in crit:
                continue
            c = crit[key]
            mdl = json.loads(json.dumps(base))
            mdl["analysis"]["methods"] = [m]
            mdl["analysis"]["surface"] = {"type": "circle", "center": [v * Ls for v in c["center"]],
                                          "radius": c["radius"] * Ls}
            r = analysis.run(model.load(mdl))["results"][m]
            sf = (r.get("critical_surface") or {}).get("support_forces") or []
            row = {"file": fname, "method": m, "brink_native": r["factor_of_safety"],
                   "status": r["status"], "batch": c["F"], "published": p.get(key),
                   "elements_crossing": count(r) if count else len(sf),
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
        import re
        short = re.sub(r"_-_duncan_page\d+_figure_[\dA-Za-z-]+?(?=_|\.sl)", "", r["file"][16:])
        mod = (short.replace("#", "\\#").replace("_", "\\_")
               .replace(".slim", "").replace(".slmd", ""))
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
