"""Rapid drawdown in brink's own input format (format 0.6): Slide2
Verification Problems #95 to #101 (Army Corps of Engineers 2-stage,
Duncan-Wright-Wong 3-stage, Lowe-Karafiath and B-bar) converted from Slide's
model files (Rocscience's; read at run time, not redistributed) and analysed
on the verification batch's critical circle of every method.  Compared with
the batch on the same circle (the same engine through Slide's file: the
format must reproduce it) and with the manual's published values.

The format has Bishop, Spencer and GLE with rapid drawdown; the published
values of #95, #99_1 (Corps of Engineers #1), #99_2 (Lowe-Karafiath) and
#99_3 (Corps of Engineers #2) are for force-equilibrium methods the format
does not have, so those models are compared with the batch only.

    python verification/drawdown_native.py
"""
from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from verification.geotextiles_native import ROOT, compare     # noqa: E402

FILES = ["slope stability #095.slim", "slope stability #096.slim",
         "slope stability #097_1.slim", "slope stability #097_2.slim",
         "slope stability #097_3.slim", "slope stability #098_1.slim",
         "slope stability #098_2.slim", "slope stability #098_3.slim",
         "slope stability #099_1.slim", "slope stability #099_2.slim",
         "slope stability #099_3.slim", "slope stability #100.slim",
         "slope stability #101.slim"]
DIRS = [ROOT.parent / "slide_runs", ROOT.parent / "Slope Stability Verification"]
METHODS = {"bishop": "bishop", "spencer": "spencer", "gle": "gle"}
#: brink.drawdown's code -> the input's method
CODE = {"ace": "army_corps_2stage", "dww": "duncan_wright_wong", "lk": "lowe_karafiath",
        "bbar": "b_bar"}


def native_from_slim(path: str) -> dict:
    """brink model (format 0.6) of a Slide rapid-drawdown model: Mohr-Coulomb
    regions, one water table (Hu = 1) before drawdown, the drawdown line
    after it, no loads or supports (asserted)."""
    from brink.drawdown import read_drawdown
    from brink.slim import read_slim
    from brink.slimmodel import build_ground
    m = read_slim(path)
    dd = read_drawdown(m)
    assert dd is not None and dd.method in CODE and dd.line and dd.interpolation == 0
    g = build_ground(m, allow_drawdown=True)
    ga = build_ground(dataclasses.replace(m, water_table=dd.line), allow_drawdown=True)
    assert g.pwp_ratio is None and g.pore_grid is None and g.water_lines is None
    assert g.phreatic is not None and ga.phreatic is not None
    assert g.weight_table is g.phreatic or np.array_equal(g.weight_table, g.phreatic)
    assert not g.kh and not g.distributed and g.crack_depth is None and g.crack_line is None
    assert not m.supports() and not g.point_loads
    assert abs(g.gamma_w - ga.gamma_w) < 1e-12
    mats, regions = {}, []
    for r in g.regions:
        mt = r.material
        assert mt.aniso is None and not mt.cu_rate and mt.power_curve is None and not mt.phi_b, \
            f"material {mt.name}: strength not expressible in brink's format"
        mats[mt.name] = {"unit_weight": mt.gamma, "cohesion": mt.c, "friction_angle": mt.phi}
        if mt.gamma_sat is not None:
            mats[mt.name]["unit_weight_saturated"] = mt.gamma_sat
        regions.append({"material": mt.name, "polygon": r.polygon.tolist()})
    und = {}
    for k, v in dd.materials.items():
        if not v.undrained or k not in mats:
            continue
        assert v.envelope_type == 0
        und[k] = ({"b_bar": v.bbar} if dd.method == "bbar"
                  else {"cohesion_r": v.cR, "friction_angle_r": v.phiR})
    # a ground surface reaching the model's base (a reservoir floor at the
    # base): the format needs the base below every ground point, so it is
    # lowered by 1e-6 m (as for #085, anchors_native.py)
    base = float(g.base_y)
    if g.surface[:, 1].min() <= base:
        base -= 1e-6
    return {"brink": "0.6", "units": "SI", "title": Path(path).stem + " (converted)",
            "geometry": {"ground_surface": g.surface.tolist(), "base_y": base},
            "materials": mats, "regions": regions,
            "water": {"water_table": g.phreatic.tolist(), "unit_weight_water": float(g.gamma_w)},
            "rapid_drawdown": {"method": CODE[dd.method], "water_table_after": ga.phreatic.tolist(),
                               "undrained_materials": und},
            "analysis": {"methods": ["bishop"], "slices": int(m.slices or 25),
                         "failure_direction": "left_to_right" if g.slide_sign > 0 else "right_to_left",
                         "surface": {"type": "circle", "center": [0, 0], "radius": 1}}}


def main() -> None:
    compare(FILES, DIRS, ROOT / "results" / "drawdown_native.json",
            ROOT / "report" / "tables" / "drawdown_native.tex",
            "Rapid drawdown in brink's own input format: Slide2 Verification \\#95 to \\#101 "
            "converted from Slide's model files (\\texttt{verification/drawdown\\_native.py}), on "
            "the verification batch's critical circle of each method.  Method: 2-stage Army Corps "
            "of Engineers (\\#95, \\#97\\_1, \\#98\\_1, \\#99\\_1), Lowe and Karafiath (\\#97\\_2, "
            "\\#98\\_2, \\#99\\_2), Duncan, Wright and Wong (\\#96, \\#97\\_3, \\#98\\_3, \\#99\\_3) "
            "and B-bar (\\#100, \\#101).  The manual publishes one method per model: Bishop, "
            "except for \\#95 and \\#99 (force-equilibrium methods the format does not have; "
            "no published value shown).  $\\Delta$: brink/reference "
            "$-$ 1.  Stage 3: slices given their drained strength in stage 3 (Duncan, Wright "
            "and Wong).", "tab:drawdown-native", "Stage 3", convert=native_from_slim,
            methods=METHODS,
            count=lambda r: r["rapid_drawdown_stages"].get("stage3_drained_slices", "--"))


if __name__ == "__main__":
    main()
