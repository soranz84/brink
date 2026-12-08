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
