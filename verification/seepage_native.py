"""Seepage in brink's own input format (format 0.5) against Slide2's
Groundwater Verification Manual, problems #002 and #007.

The two problems are re-encoded by the brink project in brink's input
format from the numbers of the published model files (geometry, conductivity
tables, boundary conditions); the model files themselves are Rocscience's
and are not redistributed.  brink solves them with rift on its own
terrain-following mesh (water.seepage), at three mesh sizes, and the total
head is compared with Slide's solution at Slide's nodes, relative to the
range of Slide's heads (the measure of report/tables/groundwater.tex, where
rift on Slide's own meshes matches to 5e-6 and 8e-6).

    python verification/seepage_native.py ["<dir with groundwater #002.slim, #007.slim>"]
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from brink.fepore import FEPoreField, _solve_terrain     # noqa: E402
from brink.model import build_ground                     # noqa: E402

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "slide_runs" / "2026-12-02" / "groundwater"
OUT = Path(__file__).resolve().parent.parent / "results" / "seepage_native.json"

_SOIL = {"unit_weight": 20, "cohesion": 5, "friction_angle": 30}
_SURF = {"type": "circle", "center": [0, 10], "radius": 10}

#: #002: 8 m x 4 m with a semicircular notch of radius 1 m centred at
#: (4, 0) in the base (the flow passes around an impervious half-cylinder);
#: total head 1 on the left side and 0 on the right side (Slide applies both
#: up to the node below the top corner), conductivity 0.864 at every
#: pressure head (Slide's two-point table).  brink's mesh has a flat base, so
#: the half-cylinder is a region of conductivity 1e-9 times the soil's (64
#: chords), represented element by element like any material boundary.
_HALF = [[4 + np.cos(t), np.sin(t)] for t in np.linspace(0, np.pi, 65)]
VP002 = {
    "brink": "0.5", "units": "SI", "title": "Groundwater #002 (re-encoded)",
    "geometry": {"ground_surface": [[0, 4], [8, 4]], "base_y": 0},
    "materials": {"water1": {**_SOIL, "hydraulic": {"ks": 0.864, "model": "table",
                                                     "table": [[-10.1936799184506, 0.864],
                                                               [0.0, 0.864]]}},
                  "impervious": {**_SOIL, "hydraulic": {"ks": 0.864e-9}}},
    "regions": [{"material": "impervious", "polygon": [[float(x), float(y)] for x, y in _HALF]},
                {"material": "water1", "polygon": [[0, 4], [8, 4], [8, 0], [0, 0]]}],
    "water": {"seepage": {"boundaries": [
        {"where": "left", "total_head": 1.0, "y": [0, 3.999]},
        {"where": "right", "total_head": 0.0, "y": [0, 3.999]}]}},
    "analysis": {"methods": ["bishop"], "surface": _SURF},
}

#: #007: section from (0, 0.2) up the face to (1.6, 1.0), flat to (2.4, 1.0),
#: base y = 0; a layer of water2 between y = 0.6 and 0.7 from the face to the
#: right side; total head 0.3 on the face up to the water level (x <= 0.203),
#: a seepage face on the rest of the face below the crest, infiltration
#: 2.1e-4 on the flat top
_T1 = [[-3.05810397554, 1e-07], [-1.3251783894, 1.4e-06], [-0.305810397554, 0.0014], [0.0, 0.0014]]
_T2 = [[-3.05810397554, 8.5e-09], [-1.3251783894, 8e-08], [-0.305810397554, 5.5e-05],
       [0.0, 5.5e-05]]
VP007 = {
    "brink": "0.5", "units": "SI", "title": "Groundwater #007 (re-encoded)",
    "geometry": {"ground_surface": [[0, 0.2], [1.6, 1.0], [2.4, 1.0]], "base_y": 0},
    "materials": {
        "water1": {**_SOIL, "hydraulic": {"ks": 0.0014, "model": "table", "table": _T1}},
        "water2": {**_SOIL, "hydraulic": {"ks": 5.5e-05, "model": "table", "table": _T2}}},
    "regions": [
        {"material": "water2", "polygon": [[0.8, 0.6], [2.4, 0.6], [2.4, 0.7], [1.0, 0.7]]},
        {"material": "water1", "polygon": [[0, 0.2], [1.6, 1.0], [2.4, 1.0], [2.4, 0], [0, 0]]}],
    "water": {"seepage": {"boundaries": [
        {"where": "ground", "total_head": 0.3, "x": [0, 0.2031]},
        {"where": "ground", "seepage_face": True, "x": [0.21, 1.59]},
        {"where": "ground", "infiltration": 0.00021, "x": [1.6, 2.4]}]}},
    "analysis": {"methods": ["bishop"], "surface": _SURF},
}

CASES = [("002", VP002, [(40, 20), (80, 40), (160, 80)]),
         ("007", VP007, [(48, 20), (96, 40), (192, 80)])]


def slide_solution(d: Path, num: str):
    from rift.slide_io import read_deck, read_heads
    path = d / f"groundwater #{num}.slim"
    deck = read_deck(path)
    heads = read_heads(path)
    ids = sorted(heads)
    xy = np.array([deck.nodes[i] for i in ids])
    h = np.array([heads[i][0] for i in ids])
    return xy, h


def main(d: Path) -> None:
    rows = []
    for num, model, meshes in CASES:
        xy, h_slide = slide_solution(d, num)
        rng = float(np.ptp(h_slide))
        dry = copy.deepcopy(model)
        dry.pop("water")
        for k in dry["materials"]:
            dry["materials"][k].pop("hydraulic")
        ground = build_ground(dry)
        for nx, ny in meshes:
            res, tm, _ = _solve_terrain(model, ground, nx, ny)
            tris = np.array([t for c in tm.elements
                             for t in ([c[0], c[1], c[2]], [c[0], c[2], c[3]])])
            f = FEPoreField(tm.nodes, tris, res.head, 9.81)
            h = f.total_head(xy[:, 0], xy[:, 1])
            ok = np.isfinite(h)
            dh = np.abs(h[ok] - h_slide[ok]) / rng
            row = {"problem": f"#{num}", "mesh": [nx, ny], "converged": bool(res.converged),
                   "iterations": int(res.iterations), "nodes_compared": int(ok.sum()),
                   "nodes_outside": int((~ok).sum()),
                   "max_rel_head_diff": float(dh.max()), "mean_rel_head_diff": float(dh.mean())}
            rows.append(row)
            print(f"#{num} mesh {nx:4d} x {ny:3d}: converged {res.converged} ({res.iterations} it), "
                  f"max |dh|/range {row['max_rel_head_diff']:.2e}, mean "
                  f"{row['mean_rel_head_diff']:.2e} ({row['nodes_compared']} Slide nodes)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"source": "Slide2 Groundwater Verification Manual #002, #007 "
                                         "(Rocscience); re-encoded, not redistributed",
                               "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR)
