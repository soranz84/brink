"""Pore pressures from a finite-element seepage analysis (rift).

A Slide model whose water method is ``groundwater`` takes its pore pressures
from Slide's finite-element seepage solution.  Its .slim archive carries the
seepage deck (.slw: mesh, conductivities, boundary conditions).  brink does
not copy Slide's solution: the deck is solved by rift's steady saturated--
unsaturated solver (``rift.slide_io.solve_deck``, verified against the
Slide2 Groundwater Verification Manual, see report/overview.tex), and the
pore pressure at a point is

    u = gamma_w * (h - y),  set to 0 where negative (no suction),

with the total head h interpolated linearly on the mesh (each element split
into triangles of its corner nodes).  Outside the mesh u = 0.  (Slide2 help,
Groundwater analysis: the slope stability analysis uses the pore pressures
of the finite-element solution; suction is not used unless an unsaturated
shear strength is defined, which is not implemented here.)

rift is an optional dependency; without it such models are refused.

Interface: the object behaves like ``brink.poregrid.PoreGrid`` for
``Ground.pore_pressure_at`` (method ``pore_pressure``), with
``clip_to_water_table = False``: the seepage solution, not the drawn water
table, decides where the soil is saturated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class SeepageUnavailable(RuntimeError):
    """The seepage solution cannot be produced (rift missing, no deck,
    transient analysis, no convergence)."""


@dataclass
class FEPoreField:
    xy: np.ndarray            # (N, 2) node coordinates
    tris: np.ndarray          # (M, 3) triangles of corner nodes
    head: np.ndarray          # (N,) total head
    gamma_w: float
    info: dict = field(default_factory=dict)
    clip_to_water_table: bool = False

    def __post_init__(self):
        import matplotlib.tri as mtri
        self._tri = mtri.Triangulation(self.xy[:, 0], self.xy[:, 1], self.tris)
        self._interp = mtri.LinearTriInterpolator(self._tri, self.head)

    def total_head(self, x, y) -> np.ndarray:
        h = self._interp(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)))
        return np.ma.filled(h, np.nan)

    def pore_pressure(self, x, y) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        h = self.total_head(x, y)
        u = self.gamma_w * (h - y)
        return np.where(np.isfinite(u) & (u > 0.0), u, 0.0)

    def suction(self, x, y) -> np.ndarray:
        """Matric suction u_a - u_w = -gamma_w (h - y) where positive (u_a = 0),
        kPa; 0 in the saturated zone and outside the mesh."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        s = -self.gamma_w * (self.total_head(x, y) - y)
        return np.where(np.isfinite(s) & (s > 0.0), s, 0.0)


def _conductivity(name: str, h: dict):
    from rift.seepage import Conductivity
    model = h.get("model", "constant")
    kw = dict(ks=float(h["ks"]), kratio=float(h.get("kratio", 1.0)),
              angle=float(h.get("angle", 0.0)), model=model)
    if model == "van_genuchten":
        kw.update(a=float(h["alpha"]), n=float(h["n"]),
                  m=float(h["m"]) if "m" in h else None)
    elif model == "gardner":
        kw.update(a=float(h["a"]), n=float(h["n"]))
    elif model == "table":
        # linear in k between the points, as rift's verified run of Slide's
        # tables (rift.slide_io.solve_deck, interp="linear")
        kw.update(table=[(float(p), float(k)) for p, k in h["table"]], table_interp="linear")
    return Conductivity(**kw)


def _water_content(h: dict, gamma_w: float):
    from rift.transient import WaterContent
    w = h["water_content"]
    model = w["model"]
    if model == "mv":
        return WaterContent(model="mv", mv=float(w["mv"]), gamma_w=gamma_w)
    if model == "van_genuchten":
        return WaterContent(model="van_genuchten", mv=float(w.get("mv", 0.0)), gamma_w=gamma_w,
                            theta_s=float(w["theta_s"]), theta_r=float(w.get("theta_r", 0.0)),
                            a=float(w["alpha"]), n=float(w["n"]),
                            m=float(w["m"]) if "m" in w else None)
    return WaterContent(model="table", table=[(float(p), float(t)) for p, t in w["table"]])


def _solve_terrain(d: dict, ground, columns: int, rows: int, step_factor: int = 1):
    """Total heads of the seepage solution on a columns x rows mesh: the
    steady solution, or with ``water.seepage.transient`` the heads at the
    end of the last stage (``step_factor`` times the given steps per stage,
    for the refinement check).  Returns ``(head, TerrainMesh, info)``."""
    from rift.terrain_seepage import solve_terrain, solve_terrain_transient
    names = list(d["materials"])
    conds = [_conductivity(k, d["materials"][k]["hydraulic"]) for k in names]
    reg_mat = np.array([names.index(r.material.name) for r in ground.regions])

    def material_at(x, y):
        idx = ground.material_at(np.asarray(x, float), np.asarray(y, float))
        return np.where(idx >= 0, reg_mat[np.clip(idx, 0, None)], -1)

    sp = d["water"]["seepage"]
    S, yb = d["geometry"]["ground_surface"], float(d["geometry"]["base_y"])
    if "transient" not in sp:
        res, tm, _ = solve_terrain(S, yb, material_at, conds, sp["boundaries"],
                                   nx=columns, ny=rows)
        if not res.converged:
            raise SeepageUnavailable(f"the seepage solution did not converge: {res.message}")
        return res.head, tm, {"iterations": res.iterations, "message": res.message}
    gw = float(d["water"].get("unit_weight_water", 9.81))
    # materials without a region need no water content (they are not meshed)
    used = {r.material.name for r in ground.regions}
    from rift.transient import WaterContent
    wcs = [_water_content(d["materials"][k]["hydraulic"], gw) if k in used
           else WaterContent(mv=0.0) for k in names]
    stages = [dict(st, steps=int(st["steps"]) * step_factor) for st in sp["transient"]["stages"]]
    steady, tr, tm, _ = solve_terrain_transient(S, yb, material_at, conds, wcs, sp["boundaries"],
                                                stages, nx=columns, ny=rows)
    if not steady.converged:
        raise SeepageUnavailable(f"the steady seepage solution of the initial boundary "
                                 f"conditions did not converge: {steady.message}")
    if not tr.converged:
        raise SeepageUnavailable(f"the transient seepage solution did not converge: "
                                 f"{tr.message}")
    return tr.heads[-1], tm, {"iterations": steady.iterations, "message": steady.message,
                              "stage_end_times_s": [float(t) for t in tr.times],
                              "steps": [int(s["steps"]) for s in stages],
                              "max_picard_iterations": int(max(tr.iterations, default=0))}


def _water_table(tm, head) -> np.ndarray:
    """A water table from the solution, per mesh column: the ponded level
    where the head at the ground exceeds the ground, otherwise the highest
    level where the pressure head changes sign (linear between nodes), or
    base_y where the column is unsaturated throughout.  Used only for the
    saturated unit weight and for ponded water; pore pressures come from
    the solution itself."""
    nx, ny = tm.nx, tm.ny
    out = []
    for i in range(nx + 1):
        col = [j * (nx + 1) + i for j in range(ny + 1)]
        y = tm.nodes[col, 1]
        psi = head[col] - y
        if psi[-1] >= 0.0:
            out.append((tm.nodes[col[-1], 0], float(head[col[-1]])))
            continue
        lvl = float(y[0])
        for j in range(ny - 1, -1, -1):
            if psi[j] >= 0.0:
                t = psi[j] / (psi[j] - psi[j + 1])
                lvl = float(y[j] + t * (y[j + 1] - y[j]))
                break
        out.append((tm.nodes[col[0], 0], lvl))
    return np.array(out)


def from_model(d: dict, ground) -> tuple["FEPoreField", np.ndarray]:
    """Pore pressures of a native model with ``water.seepage`` (format 0.5):
    a steady seepage solution by rift on a terrain-following mesh
    (``rift.terrain_seepage``), or with ``water.seepage.transient`` (format
    0.6) the transient solution at the end of the last stage (initial state:
    the steady solution of ``boundaries``; backward Euler, lumped storage),
    and a water table derived from it (:func:`_water_table`).  The same
    problem is solved on a mesh of half the element size (and, transient,
    with twice the time steps); ``info['refinement']`` gives the largest change of the
    pore pressure at the coarse mesh's element centres (kPa).  Raises
    :class:`SeepageUnavailable` without rift or without convergence."""
    try:
        import rift.terrain_seepage  # noqa: F401
    except ImportError as e:
        raise SeepageUnavailable("water.seepage needs the rift package: pip install "
                                 "git+https://github.com/soranz84/rift") from e
    gw = float(d["water"].get("unit_weight_water", 9.81))
    mesh_d = d["water"]["seepage"].get("mesh") or {}
    nx, ny = int(mesh_d.get("columns", 80)), int(mesh_d.get("rows", 20))
    head, tm, info = _solve_terrain(d, ground, nx, ny)
    tris = np.array([t for c in tm.elements for t in ([c[0], c[1], c[2]], [c[0], c[2], c[3]])])
    field = FEPoreField(tm.nodes.copy(), tris, head.copy(), gw, info=dict(info, mesh=[nx, ny]))
    transient = "transient" in d["water"]["seepage"]
    head2, tm2, _ = _solve_terrain(d, ground, 2 * nx, 2 * ny, step_factor=2 if transient else 1)
    tris2 = np.array([t for c in tm2.elements for t in ([c[0], c[1], c[2]], [c[0], c[2], c[3]])])
    fine = FEPoreField(tm2.nodes.copy(), tris2, head2.copy(), gw)
    cx, cy = tm.centroids[:, 0], tm.centroids[:, 1]
    du = np.abs(fine.pore_pressure(cx, cy) - field.pore_pressure(cx, cy))
    field.info["refinement"] = {"mesh": [2 * nx, 2 * ny], "max_pore_pressure_change_kpa":
                                float(du.max()), "max_pore_pressure_kpa":
                                float(field.pore_pressure(cx, cy).max())}
    if transient:
        field.info["refinement"]["time_steps"] = "twice the given steps per stage"
    return field, _water_table(tm, head)


def _triangles(mesh) -> np.ndarray:
    tris = []
    for conn, et in zip(mesh.connect, mesh.etype):
        c = list(conn)
        if et.startswith("tri"):
            tris.append(c[:3])
        else:
            tris.append([c[0], c[1], c[2]])
            tris.append([c[0], c[2], c[3]])
    return np.array(tris, dtype=int)


_CACHE: dict = {}


def from_slim(path: str, gamma_w: float) -> FEPoreField:
    """Solve the seepage deck of a Slide model file with rift (cached per
    file and unit weight of water)."""
    key = (str(path), float(gamma_w))
    if key in _CACHE:
        return _CACHE[key]
    try:
        from rift.slide_io import has_deck, read_deck, solve_deck
    except ImportError as e:  # optional dependency
        raise SeepageUnavailable("pore pressures from a finite-element seepage analysis "
                                 "need the rift package (pip install rift)") from e
    if not has_deck(path):
        raise SeepageUnavailable("the model file has no seepage deck (.slw) to solve")
    deck = read_deck(path)
    try:
        r, mesh, index, kinds = solve_deck(deck)
    except ValueError as e:
        raise SeepageUnavailable(str(e)) from e
    if not r.converged:
        raise SeepageUnavailable(f"rift's seepage iteration did not converge "
                                 f"({r.iterations} iterations)")
    xy = np.asarray(mesh.nodes, dtype=float)
    f = FEPoreField(xy, _triangles(mesh), np.asarray(r.head, dtype=float), gamma_w,
                    info={"solver": "rift.seepage (steady)", "nodes": int(xy.shape[0]),
                          "elements": len(mesh.connect), "iterations": int(r.iterations),
                          "conductivity_models": list(kinds)})
    if "simple-as-saturated" in kinds:
        f.info["warning"] = ("Slide's 'Simple' conductivity function is not documented; "
                             "those materials are solved as saturated")
    _CACHE[key] = f
    return f
