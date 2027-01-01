"""Slope geometry, materials and circular trial surfaces.

Conventions
-----------
* 2D plane-strain, right-handed axes, y up.  x increases to the right.
* The ground surface is a single-valued polyline ``y = g(x)``, i.e. every
  x has exactly one ground elevation.  This covers crest/flat/face/toe
  profiles but not overhangs.
* Materials are assigned by polygonal regions tested with the even-odd
  rule; the first region containing a point wins, so regions may be
  listed from most specific to least specific.
* A trial slip surface is a *circle* given by centre (xc, yc) and radius R.
  Only the lower branch ``y = yc - sqrt(R^2 - (x - xc)^2)`` is used.

All lengths are metres, stresses kPa, unit weights kN/m^3.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


# --------------------------------------------------------------------------
# Materials
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """Mohr-Coulomb material in effective stress (or total stress if phi=0)."""

    name: str
    gamma: float  # total unit weight, kN/m^3
    c: float  # effective cohesion, kPa
    phi: float  # effective friction angle, degrees
    #: Linear cohesion profile (undrained strength increasing with depth):
    #:   c(depth) = c + cu_rate * depth,  depth >= 0 measured vertically.
    #: ``cu_datum is None``: depth is measured from the top of the material's
    #: own layer locally above the point, i.e. the first boundary of the union
    #: of this material's regions met going straight up from the point (Slide2
    #: help, Undrained, "F(depth from top of layer)": depth from the top of the
    #: material layer local to the slice to the centre of the slice base).
    #: ``cu_datum`` set: depth = cu_datum - y (elevation datum).
    #: ``cu_rate == 0`` is a constant c.  A profile giving c < 0 is an error.
    cu_rate: float = 0.0
    cu_datum: float | None = None
    #: Power-curve envelope (Slide2 help, Power Curve):
    #:   tau = a (sigma_n + d)^b + c  (waviness angle 0),
    #: as ``(a, b, c, d)``; ``c`` and ``phi`` above are then unused.
    power_curve: tuple | None = None
    #: Saturated unit weight, used below the model's Water Table (Slide2 help,
    #: Unit Weight: "The Saturated Unit Weight will be used for material BELOW
    #: the Water Table"; ``gamma`` is then the unsaturated one).  None: one
    #: unit weight throughout.
    gamma_sat: float | None = None
    #: Unsaturated shear strength (Fredlund et al. 1978, as written in the
    #: Slide2 verification manual #38): tau = c' + (sigma_n - u_a) tan phi'
    #: + (u_a - u_w) tan phi_b.  Applied only where the pore pressure comes
    #: from a seepage solution that gives suction (brink.fepore); 0 = none.
    phi_b: float = 0.0
    #: Anisotropic Linear Model (Slide2 help, "Anisotropic Linear", equations
    #: read 9 Dec 2026; Mercer 2012): ``(c2, phi2, A, B, direction)`` with
    #: ``c``/``phi`` above the bedding strength (c1, phi1), ``c2``/``phi2``
    #: the rock-mass strength, A < B in degrees and ``direction`` the bedding
    #: direction: an angle in degrees from horizontal (counter-clockwise) or
    #: an (n, 2) polyline (Anisotropic Surface).  See :func:`aniso_linear`.
    aniso: tuple | None = None

    @property
    def tan_phi(self) -> float:
        return float(np.tan(np.radians(self.phi)))


def anisotropy_direction(direction, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bedding direction (degrees from horizontal) at points (x, y).

    ``direction`` is an angle (constant) or an Anisotropic Surface polyline.
    Slide2 help, "Anisotropic Surface" (read 9 Dec 2026; the page's body was
    available only as a summary): the program "first computes the point on
    the anisotropic surface that's closest to the point in space" and takes
    "the orientation of the surface at this point"; at a vertex one of the
    two adjoining segments is used, the one drawn first.  Here: the segment
    of the polyline (in its given order) nearest to the point; on a tie (the
    nearest point is a vertex) the LATER segment.  The tie rule is observed,
    not documented: Slide's solved #105 (UMO, critical surface, slice 6,
    9.98 m from both segments at the vertex (170.4, 214.7)) uses the second
    segment; adopted by the project owner on 9 Dec 2026 (question 47).

    A tie is geometric (16 Dec 2026, GitHub issue #2, adopted by the project
    owner): the nearest point of both adjoining segments is their shared
    vertex.  Otherwise the strictly nearer segment wins, however small the
    difference.  Until then distances within 1e-9 times the coordinates'
    size counted as equal; on brink's critical #105 surface a base midpoint
    1.6e-10 m nearer to the earlier segment thus took the later one, where
    Slide (owner's query of that surface) takes the earlier: Bishop 0.9645
    against Slide's 0.98523 on the same surface; with this rule and Slide's
    slice edges 0.985222.
    """
    x = np.atleast_1d(np.asarray(x, float))
    y = np.atleast_1d(np.asarray(y, float))
    if np.isscalar(direction) or np.ndim(direction) == 0:
        return np.full(x.shape, float(direction))
    P = np.asarray(direction, float)
    best = np.full(x.shape, np.inf)
    ang = np.zeros(x.shape)
    at_end = np.zeros(x.shape, bool)          # best's nearest point is its end vertex
    for k in range(len(P) - 1):
        ax, ay, bx, by = P[k, 0], P[k, 1], P[k + 1, 0], P[k + 1, 1]
        abx, aby = bx - ax, by - ay
        den = abx * abx + aby * aby
        t = ((x - ax) * abx + (y - ay) * aby) / den if den > 0.0 else np.zeros(x.shape)
        tc = np.clip(t, 0.0, 1.0)
        d = np.hypot(x - (ax + tc * abx), y - (ay + tc * aby))
        # a tie: the best so far is segment k-1 with its end vertex nearest,
        # and this segment's start vertex (the same point) is nearest too
        # (at_end is True only while the best is the previous segment)
        tie = at_end & (t <= 0.0)
        sel = (d < best) | tie
        best = np.where(sel, d, best)
        ang = np.where(sel, np.degrees(np.arctan2(aby, abx)), ang)
        at_end = np.where(sel, t >= 1.0, False)
    return ang


def aniso_linear(m: "Material", base_angle_deg: np.ndarray, x: np.ndarray, y: np.ndarray):
    """Cohesion and tan(phi) of an Anisotropic Linear material on slice bases
    inclined at ``base_angle_deg`` (from horizontal) with midpoints (x, y).

    Slide2 help, "Anisotropic Linear" (equations read 9 Dec 2026):
    alpha is the acute angle between the base and the bedding direction,
    t = (|alpha| - A) / (B - A);  t <= 0: c = c1, tan phi = tan phi1;
    0 < t < 1: c = c1 (1 - t) + c2 t, tan phi = tan phi1 (1 - t) + tan phi2 t;
    t >= 1: c = c2, tan phi = tan phi2.
    """
    c2, phi2, A, B, direction = m.aniso
    if not B > A:
        raise ValueError(f"material {m.name!r}: Anisotropic Linear needs A < B (A={A}, B={B})")
    theta = anisotropy_direction(direction, x, y)
    d = np.mod(np.asarray(base_angle_deg, float) - theta, 180.0)
    alpha = np.where(d > 90.0, 180.0 - d, d)          # acute angle, 0..90
    t = np.clip((alpha - A) / (B - A), 0.0, 1.0)
    c = m.c * (1.0 - t) + c2 * t
    tphi = m.tan_phi * (1.0 - t) + float(np.tan(np.radians(phi2))) * t
    return c, tphi


@dataclass
class Region:
    """Polygon of material.  ``polygon`` must be a closed ring (no repeat)."""

    material: Material
    polygon: np.ndarray
    # Pore-pressure ratio of this region alone, overriding the ground's global value.
    # Needed as soon as a case mixes a drained granular fill (ru = 0) with a wet
    # in-situ soil (ru > 0): a free-draining berm has no excess pore pressure, and
    # applying the soil's ru to it makes the berm's own face fail instead of the slope.
    ru: float | None = None
    #: Infinite-strength zone (e.g. bedrock): a slip surface may not pass
    #: through it.  Its c and phi are placeholders and never enter a result.
    excluded: bool = False
    #: Water surface of this material when the ground uses per-material water
    #: surfaces (``Ground.water_lines`` set): a key of ``water_lines`` ("wt" for
    #: the water table, "pz<N>" for piezometric line N) or None (no pore
    #: pressure).  Ignored otherwise.
    water_surface: str | None = None
    #: Hu coefficient (Slide2 help, Water Parameters): pressure head =
    #: Hu x vertical distance to the water surface; ``None`` = Auto Hu
    #: (cos^2 of the water-surface inclination above the point).
    hu: float | None = 1.0

    def __post_init__(self) -> None:
        self.polygon = np.asarray(self.polygon, dtype=float)
        if self.polygon.ndim != 2 or self.polygon.shape[1] != 2:
            raise ValueError("region polygon must be an (n, 2) array")

    def bbox(self) -> tuple[float, float, float, float]:
        p = self.polygon
        return p[:, 0].min(), p[:, 0].max(), p[:, 1].min(), p[:, 1].max()


def _points_in_polygon(
    px: np.ndarray, py: np.ndarray, poly: np.ndarray
) -> np.ndarray:
    """Even-odd (ray casting) test, vectorised over the query points."""
    inside = np.zeros(px.shape, dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if y1 == y2:
            continue
        cond = (y1 > py) != (y2 > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cond & (px < x_cross)
    return inside


def _point_segment_dist(px, py, ax, ay, bx, by):
    """Unsigned distance from points to a segment, vectorised over points."""
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= 0.0:
        return np.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = np.clip(t, 0.0, 1.0)
    return np.hypot(px - (ax + t * abx), py - (ay + t * aby))


#: Distance (relative to the model width) within which a slice base counts as
#: lying on a weak layer: round-off only
WEAK_LAYER_TOL = 1e-7


@dataclass
class WeakLayer:
    """A zero-thickness weak layer: a polyline with its own strength.

    Slide2 help, "Weak Layer" (read 9 Dec 2026): "A Weak Layer boundary is an
    independent modelling entity and is not considered part of the model
    boundary geometry.  It does NOT get intersected with other boundary
    types, and cannot be used to define material regions.  It is only used
    for the specific purpose of defining a boundary which has strength
    properties."  A slice whose base lies on the layer takes the layer's
    strength (:meth:`Ground.weak_layer_index`); the clipping of slip surfaces
    to the layers is :func:`brink.weaklayer.clip`.
    """

    points: np.ndarray       # (n, 2) polyline, n >= 2, in the order given
    material: Material
    name: str = ""

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[0] < 2 or self.points.shape[1] != 2:
            raise ValueError("a weak layer needs a polyline of at least two (x, y) points")
        m = self.material
        if m.cu_rate != 0.0 or m.power_curve is not None:
            raise ValueError(f"weak layer {self.name!r}: only a Mohr-Coulomb material "
                             "with constant c is implemented")

    def distance(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Distance of points to the layer polyline."""
        P = self.points
        d = np.full(np.shape(px), np.inf)
        for k in range(len(P) - 1):
            d = np.minimum(d, _point_segment_dist(px, py, P[k, 0], P[k, 1],
                                                  P[k + 1, 0], P[k + 1, 1]))
        return d


# --------------------------------------------------------------------------
# Ground profile and stratigraphy
# --------------------------------------------------------------------------
@dataclass
class Ground:
    """Ground surface polyline plus the material regions below it."""

    surface: np.ndarray  # (n, 2) strictly increasing x
    regions: list[Region]
    base_y: float  # bottom of the analysed domain
    pwp_ratio: float | None = None  # optional ru mode: u = ru * sigma_v
    phreatic: np.ndarray | None = None  # optional water table polyline
    gamma_w: float = 9.81
    slide_sign: float = 1.0  # +1 slope descends to the right, -1 to the left
    # Tension crack: soil within `crack_depth` below the surface cannot sustain
    # tension, so the slip surface terminates in a vertical crack through that
    # zone.  If `crack_water`, the crack is assumed full of water and the
    # hydrostatic resultant acts on the crack face (see lem.truncate_at_crack).
    crack_depth: float | None = None
    crack_water: bool = True
    #: Partly filled crack (used only when ``crack_water`` is False), one of
    #: ("depth", d): water d deep above the crack bottom; ("line", polyline):
    #: water up to a given level line (a piezometric line); ("intersect",
    #: None): water up to the level the model's water surface reaches at the
    #: crack bottom (pore pressure there / gamma_w); ("fraction", f): water
    #: up to f times the crack's depth.  Each is clipped to the
    #: crack.  None: dry.  (2 Dec 2026; Slide model keys depth / piezo /
    #: intersect, read by slimmodel.)
    crack_water_level: tuple | None = None
    #: Slide-style tension crack: a polyline giving the *bottom* of the crack
    #: zone.  A trial slip surface is truncated where it crosses this line on the
    #: crest side, and (when ``crack_water``) the water standing in the crack
    #: pushes on the vertical face left by the truncation.  When set, it takes
    #: precedence over ``crack_depth``.
    crack_line: np.ndarray | None = None
    #: x of each vertical step in the ground profile (a retaining wall).  The
    #: profile carries both elevations separated by 1e-9 m so that ``y_top``
    #: stays single-valued; no slip surface may straddle one of these x.
    steps: np.ndarray | None = None
    #: Per-material water surfaces (29 Nov 2026): {key: (n, 2) polyline sorted
    #: by x}; each region names its line in ``Region.water_surface`` and its
    #: Hu in ``Region.hu``.  None: every point uses ``phreatic`` with Hu = 1
    #: (the original model).  ``phreatic`` still defines ponded water.
    water_lines: dict | None = None
    #: Water-pressure grid (``brink.poregrid.PoreGrid``) for the regions
    #: whose ``water_surface`` is "grid"; other regions have u = 0.  Above
    #: ``phreatic`` (if any) u = 0 (Slide2 help, Water Pressure Grid).
    pore_grid: object | None = None
    #: lower edge of the External Boundary (``lower_boundary``), for
    #: composite surfaces; None if unknown
    bottom: np.ndarray | None = None
    #: Slide's "Create Tension Crack For Reverse Curvature Surfaces": a
    #: circular slip surface still below the ground at the end of its lower
    #: half ends there with a vertical crack (circle_ground_interval)
    reverse_curvature: bool = False
    #: The Water Table that separates unsaturated from saturated unit weight
    #: (``Material.gamma_sat``); defaults to ``phreatic``.  A rapid-drawdown
    #: stage after drawdown keeps the model's (initial) Water Table here while
    #: ``phreatic`` is the drawdown line (30 Nov 2026).
    weight_table: np.ndarray | None = None
    #: Weak layers (:class:`WeakLayer`), in the model's order; None or empty:
    #: none (9 Dec 2026)
    weak_layers: list | None = None
    #: Distributed surface loads (:class:`brink.loads.DistributedLoad`) of a
    #: native model (format 0.3, 12 Dec 2026); brink.analysis passes them to
    #: the solvers.  The verification batch passes its loads itself and
    #: leaves this None.
    distributed: list | None = None
    #: Point loads on the ground surface (:class:`brink.lem.PointLoad`) of a
    #: native model (format 0.6, 15 Dec 2026); brink.analysis passes those
    #: strictly between the ends of a slip surface to the solvers.
    point_loads: list | None = None
    #: Pseudo-static horizontal seismic coefficient of a native model (format
    #: 0.4, 12 Dec 2026): a force kh * W at each slice's centroid, in the
    #: direction of sliding (lem._seismic_terms); brink.analysis passes it
    #: to the solvers.  The verification batch passes its own and leaves 0.
    kh: float = 0.0
    #: Pseudo-static vertical seismic coefficient of a native model (format
    #: 0.6, 16 Dec 2026): a vertical force kv * W at each slice's centroid,
    #: positive DOWNWARD (adds to the weight; as SLOPE/W's slice tables show
    #: for a positive coefficient); brink.analysis applies it as point loads.
    #: The horizontal force stays kh * W with the unfactored weight.
    kv: float = 0.0
    #: Rapid drawdown of a native model (format 0.6, 16 Dec 2026):
    #: (brink.drawdown.DrawdownSpec, Ground after drawdown); brink.analysis
    #: then runs the staged analysis on every circle.  The verification batch
    #: runs the stages itself and leaves None.
    drawdown: tuple | None = None

    def __post_init__(self) -> None:
        self.surface = np.asarray(self.surface, dtype=float)
        if self.surface.ndim != 2 or self.surface.shape[1] != 2:
            raise ValueError("surface must be an (n, 2) array")
        if np.any(np.diff(self.surface[:, 0]) <= 0):
            raise ValueError("surface x must be strictly increasing")
        if self.phreatic is not None:
            self.phreatic = np.asarray(self.phreatic, dtype=float)
        if self.weight_table is None and self.phreatic is not None:
            self.weight_table = self.phreatic
        if not self.regions:
            raise ValueError("at least one region is required")
        self._xs = [float(v) for v in self.surface[:, 0]]
        self._ys = [float(v) for v in self.surface[:, 1]]
        # multipliers applied on top of the nominal materials, used by the
        # reliability loop so that a realisation does not rebuild the stratigraphy
        self.mult_c: float = 1.0
        self.mult_tanphi: float = 1.0
        self.mult_gamma: float = 1.0
        self.ru_override: float | None = None
        # Sign convention for the base inclination.  Bishop's formula uses
        # sin(alpha) = (xc - x)/R for a slope that descends to the right and
        # the opposite for one that descends to the left, so that the driving
        # term is positive in the direction the mass actually slides.  The
        # facing is taken from the steepest segment of the ground surface.
        dydx = np.diff(self.surface[:, 1]) / np.diff(self.surface[:, 0])
        self.slide_sign = 1.0 if dydx[int(np.argmax(np.abs(dydx)))] < 0 else -1.0

    # -- elevations -------------------------------------------------------
    @property
    def x_min(self) -> float:
        return float(self.surface[0, 0])

    @property
    def x_max(self) -> float:
        return float(self.surface[-1, 0])

    @property
    def y_max(self) -> float:
        return float(self.surface[:, 1].max())

    def y_top(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        xs, ys = self.surface[:, 0], self.surface[:, 1]
        xc = np.clip(x, xs[0], xs[-1])
        return np.interp(xc, xs, ys)

    def y_top_scalar(self, x: float) -> float:
        """Ground elevation at a scalar x, without numpy overhead.

        Called from the bisection inside the circle/ground intersection, which
        otherwise dominates the runtime of the whole search.
        """
        xs, ys = self._xs, self._ys
        if x <= xs[0]:
            return ys[0]
        if x >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        t = (x - xs[lo]) / (xs[hi] - xs[lo])
        return ys[lo] + t * (ys[hi] - ys[lo])

    def y_crack(self, x: np.ndarray | float) -> np.ndarray:
        """Crack-bottom elevation from ``crack_line``; NaN outside its span."""
        x = np.asarray(x, dtype=float)
        if self.crack_line is None:
            return np.full(x.shape, np.nan)
        xs, ys = self.crack_line[:, 0], self.crack_line[:, 1]
        out = np.interp(x, xs, ys)
        outside = (x + 1e-12 < xs[0]) | (x - 1e-12 > xs[-1])
        return np.where(outside, np.nan, out)

    def y_water(self, x: np.ndarray | float) -> np.ndarray:
        """Water table elevation; -inf where there is no water table."""
        x = np.asarray(x, dtype=float)
        if self.phreatic is None:
            return np.full(x.shape, -np.inf)
        return np.interp(x, self.phreatic[:, 0], self.phreatic[:, 1])

    # -- materials --------------------------------------------------------
    def region_pack(self) -> tuple:
        """The region polygons as flat arrays for the compiled kernels:
        x, y, start of each polygon, bounding boxes (cached)."""
        pk = getattr(self, "_mat_pack", None)
        if pk is None:
            polys = [np.asarray(r.polygon, dtype=np.float64) for r in self.regions]
            starts = np.zeros(len(polys) + 1, dtype=np.int64)
            starts[1:] = np.cumsum([p_.shape[0] for p_ in polys])
            allp = np.concatenate(polys)
            bb = np.array([r.bbox() for r in self.regions], dtype=np.float64)
            pk = (np.ascontiguousarray(allp[:, 0]), np.ascontiguousarray(allp[:, 1]),
                  starts, *(np.ascontiguousarray(bb[:, k]) for k in range(4)))
            self._mat_pack = pk
        return pk

    def material_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Region index per query point; -1 for points outside every region."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        from . import _kernels
        if _kernels.HAVE_NUMBA:
            # compiled first pass, same tests (29 Nov 2026; tests/test_kernels.py)
            pk = self.region_pack()
            out = _kernels.material_index(pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], pk[6],
                                          np.ascontiguousarray(x.ravel()),
                                          np.ascontiguousarray(y.ravel())).reshape(x.shape)
            out = out.astype(int)
        else:
            out = np.full(x.shape, -1, dtype=int)
            for i, reg in enumerate(self.regions):
                x0, x1, y0, y1 = reg.bbox()
                cand = (out == -1) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                if not cand.any():
                    continue
                sub = _points_in_polygon(x[cand], y[cand], reg.polygon)
                idx = np.flatnonzero(cand)[sub]
                out[idx] = i
        if np.any(out < 0):
            # points exactly on a region boundary (e.g. a trial circle tangent
            # to the domain base, or a slice end sitting on the x-boundary) are
            # tested again a hair inside the domain, in both axes
            for eps in (1e-6, 1e-5, 1e-4):
                offsets = [(0.0, eps), (eps, 0.0), (-eps, 0.0), (0.0, -eps),
                           (eps, eps), (-eps, eps), (eps, -eps), (-eps, -eps)]
                for dx, dy in offsets:
                    miss = out < 0
                    if not miss.any():
                        break
                    for i, reg in enumerate(self.regions):
                        cand = miss & (out < 0)
                        if not cand.any():
                            break
                        sub = _points_in_polygon(
                            x[cand] + dx, y[cand] + dy, reg.polygon
                        )
                        idx = np.flatnonzero(cand)[sub]
                        out[idx] = i
                if not np.any(out < 0):
                    break

        if np.any(out < 0):
            # A point that lies on a shared region edge (or within floating-point
            # noise of one) can fail every even-odd test.  It is nonetheless on the
            # model, so assign it to the region whose boundary is nearest: at the
            # 1e-6 m scale where this triggers, that is the correct region.
            miss = np.flatnonzero(out < 0)
            px, py = x[miss], y[miss]
            best = np.full(px.shape, np.inf)
            best_i = np.full(px.shape, -1, dtype=int)
            for i, reg in enumerate(self.regions):
                poly = reg.polygon
                d = np.full(px.shape, np.inf)
                for k in range(poly.shape[0]):
                    ax, ay = poly[k]
                    bx, by = poly[(k + 1) % poly.shape[0]]
                    d = np.minimum(d, _point_segment_dist(px, py, ax, ay, bx, by))
                take = d < best
                best[take] = d[take]
                best_i[take] = i
            out[miss] = best_i
        return out

    def with_overrides(
        self,
        mult_c: float = 1.0,
        mult_tanphi: float = 1.0,
        mult_gamma: float = 1.0,
        ru: float | None = None,
    ) -> "Ground":
        """Shallow copy sharing geometry, with material multipliers applied."""
        g = copy.copy(self)
        g.mult_c = float(mult_c)
        g.mult_tanphi = float(mult_tanphi)
        g.mult_gamma = float(mult_gamma)
        g.ru_override = None if ru is None else float(ru)
        return g

    def y_weight_table(self, x) -> np.ndarray:
        """Elevation of the Water Table that separates unsaturated from
        saturated unit weight; -inf where there is none."""
        x = np.asarray(x, dtype=float)
        if self.weight_table is None:
            return np.full(x.shape, -np.inf)
        wt = np.asarray(self.weight_table, dtype=float)
        return np.interp(x, wt[:, 0], wt[:, 1])

    def unit_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """(unsaturated, saturated) unit weight per region; the saturated one
        equals the unsaturated where the material has none, or where the
        model has no Water Table (the option needs one)."""
        g = np.array([r.material.gamma for r in self.regions], dtype=float)
        if self.weight_table is None:
            return g, g.copy()
        gs = np.array([r.material.gamma if r.material.gamma_sat is None
                       else r.material.gamma_sat for r in self.regions], dtype=float)
        return g, gs

    def gamma_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        idx = self.material_at(x, y)
        g, gs = self.unit_weights()
        if np.any(idx < 0):
            raise ValueError(
                "point outside every material region - extend the region polygons"
            )
        below = np.asarray(y, dtype=float) < self.y_weight_table(x)
        return np.where(below, gs[idx], g[idx]) * self.mult_gamma

    def strength_at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idx = self.material_at(x, y)
        if np.any(idx < 0):
            raise ValueError(
                "point outside every material region - extend the region polygons"
            )
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        c = np.array([r.material.c for r in self.regions])[idx].astype(float)
        tphi = np.array([r.material.tan_phi for r in self.regions])
        for i in np.unique(idx):
            m = self.regions[i].material
            if m.cu_rate == 0.0:
                continue
            sel = idx == i
            if m.cu_datum is not None:
                depth = m.cu_datum - y[sel]
            else:
                depth = self.layer_top(m.name, x[sel], y[sel]) - y[sel]
            c[sel] = m.c + m.cu_rate * np.maximum(depth, 0.0)
            if np.any(c[sel] < 0.0):
                raise ValueError(
                    f"cohesion profile of material {m.name!r} gives c < 0")
        return c * self.mult_c, tphi[idx] * self.mult_tanphi

    def weak_layer_index(self, xa, ya, xb, yb, active=None) -> np.ndarray:
        """Index of the weak layer each slice base (chord from (xa, ya) to
        (xb, yb)) lies on, -1 for none.

        A base lies on a layer when both its ends are within
        ``WEAK_LAYER_TOL`` (relative to the model width) of the layer
        polyline.  The help says only that "failure surfaces which coincide
        with a weak layer will use the strength parameters assigned to the
        weak layer"; the tolerance is this project's (round-off only).  If a
        base lies on several layers (overlapping layers), the first in the
        model's order wins.  ``active``: indices of the layers switched on
        (a case of automatic case generation, :mod:`brink.weaklayer`); None:
        all.
        """
        xa = np.atleast_1d(np.asarray(xa, float))
        out = np.full(xa.shape, -1, dtype=int)
        if not self.weak_layers:
            return out
        tol = WEAK_LAYER_TOL * max(1.0, float(np.ptp(self.surface[:, 0])))
        ya, xb, yb = (np.atleast_1d(np.asarray(v, float)) for v in (ya, xb, yb))
        for k, wl in enumerate(self.weak_layers):
            if active is not None and k not in active:
                continue
            on = (wl.distance(xa, ya) <= tol) & (wl.distance(xb, yb) <= tol)
            out[(out < 0) & on] = k
        return out

    def envelope_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
        """(n, 4) power-curve parameters (a, b, c, d) per point, NaN rows for
        Mohr-Coulomb materials; None when no material has a power curve."""
        if not any(r.material.power_curve for r in self.regions):
            return None
        idx = self.material_at(x, y)
        tab = np.array([r.material.power_curve if r.material.power_curve
                        else (np.nan,) * 4 for r in self.regions], dtype=float)
        out = tab[np.clip(idx, 0, None)]
        out[idx < 0] = np.nan
        return out

    def layer_top(self, name: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Elevation of the top of material ``name``'s layer straight above (x, y).

        The layer is the union of every region of that material; its boundary
        is the set of polygon edges not shared by two of those regions.  The top
        is the lowest boundary crossing of the vertical through x at or above y.
        A point with no crossing above it (outside the layer) returns y.
        """
        cache = self.__dict__.setdefault("_layer_edges", {})
        if name not in cache:
            count: dict = {}
            for r in self.regions:
                if r.material.name != name:
                    continue
                p = r.polygon
                for k in range(p.shape[0]):
                    a = tuple(np.round(p[k], 9))
                    b = tuple(np.round(p[(k + 1) % p.shape[0]], 9))
                    key = (a, b) if a <= b else (b, a)
                    count[key] = count.get(key, 0) + 1
            edges = np.array([[*a, *b] for (a, b), n in count.items()
                              if n == 1 and a[0] != b[0]], dtype=float)
            cache[name] = edges.reshape(-1, 4)
        e = cache[name]
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = y.copy()
        if e.shape[0] == 0:
            return out
        x0, y0, x1, y1 = e[:, 0], e[:, 1], e[:, 2], e[:, 3]   # x0 < x1
        X = x[:, None]
        t = (X - x0) / (x1 - x0)
        ye = y0 + t * (y1 - y0)
        ok = (x0 <= X) & (X <= x1) & (ye >= y[:, None] - 1e-9)
        top = np.where(ok, ye, np.inf).min(axis=1)
        return np.where(np.isfinite(top), top, out)

    # -- pore pressure ----------------------------------------------------
    def pore_pressure_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Pore pressure at a point (kPa, compression positive).

        Two supported models, chosen by the case definition:

        * ``ru`` model: ``u = ru * sigma_v`` with ``sigma_v`` the total
          vertical overburden stress at the point.
        * phreatic-line model: hydrostatic below the water table,
          ``u = gamma_w * (y_wt - y)``; zero above it.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        ru = self.pwp_ratio if self.ru_override is None else self.ru_override
        if ru is not None:
            ru_field = np.full(x.shape, float(ru))
            per_region = np.array(
                [np.nan if r.ru is None else float(r.ru) for r in self.regions]
            )
            if np.any(np.isfinite(per_region)):
                idx = self.material_at(x, y)
                ok = idx >= 0
                override = np.where(ok, per_region[np.clip(idx, 0, None)], np.nan)
                ru_field = np.where(np.isfinite(override), override, ru_field)
            if not np.any(ru_field):
                return np.zeros(x.shape)
            return ru_field * self._sigma_v(x, y)
        if self.pore_grid is not None:
            idx = self.material_at(x, y)
            on = np.array([r.water_surface == "grid" for r in self.regions])
            use = (idx >= 0) & on[np.clip(idx, 0, None)]
            u = np.zeros(x.shape)
            if np.any(use):
                u[use] = self.pore_grid.pore_pressure(x[use], y[use])
            # a seepage solution (brink.fepore) decides itself where the soil
            # is saturated; a water-pressure grid is clipped at the water table
            if self.phreatic is not None and getattr(self.pore_grid, "clip_to_water_table", True):
                u = np.where(y > self.y_water(x), 0.0, u)
            return u
        if self.water_lines is not None:
            return self._pore_by_material(x, y)
        if self.phreatic is None:
            return np.zeros(x.shape)
        y_wt = self.y_water(x)
        return self.gamma_w * np.maximum(0.0, y_wt - y)

    def suction_cohesion_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Extra cohesion (u_a - u_w) tan(phi_b) from matric suction, kPa.

        Non-zero only where the pore pressures come from a seepage solution
        that reports suction (``pore_grid.suction``) and the material has
        ``phi_b`` > 0; u_a = 0 (atmospheric pore air)."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        out = np.zeros(x.shape)
        if self.pore_grid is None or not hasattr(self.pore_grid, "suction"):
            return out
        tb = np.array([np.tan(np.radians(getattr(r.material, "phi_b", 0.0) or 0.0))
                       if r.water_surface == "grid" else 0.0 for r in self.regions])
        if not np.any(tb > 0):
            return out
        idx = self.material_at(x, y)
        t = np.where(idx >= 0, tb[np.clip(idx, 0, None)], 0.0)
        use = t > 0
        if np.any(use):
            out[use] = self.pore_grid.suction(x[use], y[use]) * t[use]
        return out

    def _pore_by_material(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Pore pressure with per-material water surfaces (Slide2 help, Water
        Parameters; Add Piezometric Line).

        ``u = gamma_w * h * Hu`` with ``h`` the vertical distance from the
        point up to the material's water surface (water table or piezometric
        line; ``u = 0`` where the surface is below the point); Hu is the
        material's value or, for Auto Hu, ``cos^2(alpha)`` with ``alpha`` the
        inclination of the water surface above the point.  A material with no
        water surface has ``u = 0``.  Where the material's water surface does
        not extend above the point the pore pressure is undefined (NaN): the
        help states that no safety factor is then calculated for that surface,
        and ``build_slices`` returns no slices.
        """
        u = np.zeros(x.shape)
        idx = self.material_at(x, y)
        for k in np.unique(idx):
            if k < 0:
                continue
            reg = self.regions[int(k)]
            if reg.water_surface is None:
                continue
            line = self.water_lines[reg.water_surface]
            sel = idx == k
            xs, ys = line[:, 0], line[:, 1]
            xk = x[sel]
            span = max(1.0, float(xs[-1] - xs[0]))
            inside = (xk >= xs[0] - 1e-9 * span) & (xk <= xs[-1] + 1e-9 * span)
            h = np.interp(xk, xs, ys) - y[sel]
            if reg.hu is None:                       # Auto Hu = cos^2(alpha)
                i = np.clip(np.searchsorted(xs, xk, side="right") - 1, 0, len(xs) - 2)
                t = (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
                hu = 1.0 / (1.0 + t * t)
            else:
                hu = float(reg.hu)
            uk = self.gamma_w * hu * np.maximum(0.0, h)
            u[sel] = np.where(inside, uk, np.nan)
        return u

    def _sigma_v(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Total vertical stress from the ground surface down to y.

        One vectorised material lookup over all (slice, Gauss-point) pairs; the
        previous version called the lookup once per Gauss point and dominated the
        profile of the whole reliability evaluation.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        xi, wi = np.polynomial.legendre.leggauss(8)
        y_t = self.y_top(x)
        half = 0.5 * (y_t - y)
        mid = 0.5 * (y_t + y)
        yy = mid[:, None] + half[:, None] * xi[None, :]
        xx = np.repeat(x[:, None], xi.size, axis=1)
        gammas = self.gamma_at(xx.ravel(), yy.ravel()).reshape(xx.shape)
        return (gammas * (wi[None, :] * half[:, None])).sum(axis=1)


# --------------------------------------------------------------------------
# Circular trial surface
# --------------------------------------------------------------------------
@dataclass
class Circle:
    xc: float
    yc: float
    R: float

    def y_lower(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        d = (x - self.xc) / self.R
        d = np.clip(d, -1.0, 1.0)
        return self.yc - self.R * np.sqrt(np.maximum(0.0, 1.0 - d * d))

    def sin_alpha(self, x: np.ndarray | float, slide_sign: float = 1.0) -> np.ndarray:
        """Signed sin(alpha) with the slope's sliding direction positive."""
        x = np.asarray(x, dtype=float)
        return np.clip(slide_sign * (self.xc - x) / self.R, -1.0, 1.0)

    def arc_length(self, x0: float, x1: float, n: int = 2001) -> float:
        x = np.linspace(x0, x1, n)
        s = self.sin_alpha(x)
        integrand = 1.0 / np.sqrt(np.maximum(1e-12, 1.0 - s * s))
        return float(np.trapezoid(integrand, x))

    def contains(self, p: Sequence[float], tol: float = 0.0) -> bool:
        return float(np.hypot(p[0] - self.xc, p[1] - self.yc)) <= self.R + tol


@dataclass
class PolylineSurface:
    """A non-circular slip surface given as a polyline.

    The surface is described by ``points`` sorted by x; the elevation at any x is
    the linear interpolation between them, and only its lower side is used (a
    slip surface is single-valued in x, like the ground profile).  Slices are cut
    vertically and each base is the chord between the surface's two points at the
    slice edges -- the same construction used for a circle, so the slice
    machinery is shared and only the surface differs.
    """

    points: np.ndarray

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=float)
        if self.points.ndim != 2 or self.points.shape[1] != 2:
            raise ValueError("surface points must be an (n, 2) array")
        if self.points.shape[0] < 2:
            raise ValueError("a slip surface needs at least two points")
        if np.any(np.diff(self.points[:, 0]) <= 0.0):
            raise ValueError("surface x must be strictly increasing")

    def y_lower(self, x: np.ndarray | float) -> np.ndarray:
        x_a = np.asarray(x, dtype=float)
        xc = np.clip(x_a, self.points[0, 0], self.points[-1, 0])
        return np.interp(xc, self.points[:, 0], self.points[:, 1])

    @property
    def x_entry(self) -> float:
        return float(self.points[0, 0])

    @property
    def x_exit(self) -> float:
        return float(self.points[-1, 0])

    @property
    def R(self) -> float:
        """Not defined: there is no single radius for a general surface."""
        raise AttributeError("a polyline surface has no radius")

    def length(self, n: int = 4001) -> float:
        x = np.linspace(self.x_entry, self.x_exit, n)
        y = self.y_lower(x)
        return float(np.sum(np.hypot(np.diff(x), np.diff(y))))

    def with_ends_on_ground(self, ground: "Ground") -> "PolylineSurface":
        """Extend the two end segments until they leave the soil body.

        Slide extends a specified non-circular surface along its end segments
        until it daylights; this reproduces that, so the surface spans a closed
        sliding mass rather than stopping in mid-air.  "Leaving the soil" means
        the extended point reaches the ground surface from below (the usual
        daylight) or reaches the modelled base (a surface that runs out of the
        bottom of the model).
        """
        pts = self.points.copy()
        gs = ground.surface
        scale = max(1.0, float(np.ptp(gs[:, 0])), float(np.ptp(gs[:, 1])))

        def on_ground(p) -> bool:
            # Distance to the ground polyline, not y_top(x): at a vertical face
            # (a wall toe, say) y_top returns the elevation of one side of the
            # step, so an end sitting exactly on the toe looked like a point
            # inside the soil and was extended through the foundation to the
            # model base (Verification Problem #48 until 27 Nov 2026).
            best = np.inf
            for i in range(len(gs) - 1):
                s0, s1 = gs[i], gs[i + 1]
                seg = s1 - s0
                L2 = float(seg @ seg)
                t = 0.0 if L2 == 0.0 else float(np.clip((p - s0) @ seg / L2, 0.0, 1.0))
                best = min(best, float(np.hypot(*(p - (s0 + t * seg)))))
            return best <= 1e-6 * scale

        for at_start in (True, False):
            a = pts[0] if at_start else pts[-1]
            b = pts[1] if at_start else pts[-2]
            if on_ground(a):
                continue                  # the end already daylights
            d = a - b
            nrm = float(np.hypot(d[0], d[1]))
            if nrm <= 0.0:
                continue
            d = d / nrm

            def outside(t: float) -> bool:
                x = a[0] + t * d[0]
                y = a[1] + t * d[1]
                g = float(ground.y_top(np.array([x]))[0])
                return y >= g or y <= ground.base_y

            lo, hi = 0.0, 1.0
            for _ in range(60):
                if outside(hi):
                    break
                lo, hi = hi, hi * 2.0
            else:
                continue                      # never leaves the soil
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                if outside(mid):
                    hi = mid
                else:
                    lo = mid
            if lo <= 1e-6:
                continue          # the end already sits on the ground
            new_pt = (a + lo * d).reshape(1, 2)
            pts = np.vstack([new_pt, pts]) if at_start else np.vstack([pts, new_pt])
        return PolylineSurface(pts)


def circle_ground_interval(
    ground: Ground, circle: Circle, n_scan: int = 100
) -> tuple[float, float] | None:
    """Largest x-interval where the circle's lower arc lies below the ground.

    Returns ``(x_entry, x_exit)`` or ``None`` when the arc is everywhere above
    the ground (no sliding mass).  The scan is vectorised; the bisection on
    ``f(x) = y_ground(x) - y_arc(x)`` is deliberately scalar and arithmetic-only,
    because it used to dominate the runtime of the whole critical-surface search.
    """
    from . import _kernels
    if _kernels.HAVE_NUMBA and type(circle) is Circle:
        # compiled: the same scan, choice and bisection (29 Nov 2026;
        # tests/test_kernels.py checks identity with the code below)
        gx = getattr(ground, "_gx", None)
        if gx is None:
            gx = np.ascontiguousarray(ground.surface[:, 0], dtype=np.float64)
            ground._gx = gx
            ground._gy = np.ascontiguousarray(ground.surface[:, 1], dtype=np.float64)
        ok, xe, xx = _kernels.ground_interval(gx, ground._gy, float(circle.xc),
                                              float(circle.yc), float(circle.R), int(n_scan),
                                              bool(getattr(ground, "reverse_curvature", False)))
        return (xe, xx) if ok else None
    x_a = max(circle.xc - circle.R, ground.x_min)
    x_b = min(circle.xc + circle.R, ground.x_max)
    if x_b <= x_a:
        return None
    xs = np.linspace(x_a, x_b, n_scan)
    # Ground-surface vertices are added to the scan (28 Nov 2026).  Where the
    # arc rises above the ground and dips back in (it leaves the soil at a toe
    # corner and re-enters beyond it), the gap always contains a surface
    # vertex: over one straight ground segment, ground - arc is concave, so it
    # cannot be negative between two positive ends.  A gap narrower than the
    # scan spacing was missed before, and the sliding mass ran on to the model
    # edge: on Slide's critical #073 circle (gap 0.7 m at the toe, spacing
    # 1.3 m) this gave Bishop 3.28 against Slide's 1.762.
    sv = ground.surface[:, 0]
    sv = sv[(sv > x_a) & (sv < x_b)]
    if sv.size:
        xs = np.union1d(xs, sv)
    f = ground.y_top(xs) - circle.y_lower(xs)
    inside = f > 0.0
    if not inside.any():
        return None

    best_len, best_i, best_j = 0, None, None
    i = 0
    n = inside.size
    while i < n:
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and inside[j + 1]:
            j += 1
        if (j - i) > best_len:
            best_len, best_i, best_j = j - i, i, j
        i = j + 1
    if best_i is None:
        return None
    # The lower arc must leave the soil through the ground surface at both
    # ends (29 Nov 2026).  If the interval runs to the end of the lower
    # half-circle (x = xc -/+ R, not the model edge) with ground still above
    # the arc, the "sliding mass" would end in a vertical cut through soil
    # carrying no shear: not a mechanism.  Such circles arise when the centre
    # lies below the crest; on #085 one (centre 18.36, 20; R 10) gave Bishop
    # 0.93 against a valid minimum of 1.52.
    # (a gap below 1e-6 R is round-off: an arc ending exactly on the ground,
    # e.g. a centre at crest level, is admissible)
    # With Slide's "Create Tension Crack For Reverse Curvature Surfaces"
    # (``reverse_curvature: 1``, set in 214 of the 250 verification models;
    # Slide2 help, error code -114) such a run is not rejected: the slip
    # surface ends at the horizontal diameter (x = xc -/+ R) and the mass is
    # closed by a vertical, dry tension crack up to the ground.  Slide's
    # #092-1 analyses 207 of its 1922 circles so (1 Dec 2026).
    tol_end = 1e-6 * max(1.0, circle.R)
    if not getattr(ground, "reverse_curvature", False) and (
            (best_i == 0 and circle.xc - circle.R > ground.x_min and f[0] > tol_end) or
            (best_j == inside.size - 1 and circle.xc + circle.R < ground.x_max
             and f[-1] > tol_end)):
        return None

    xc, yc, R2 = circle.xc, circle.yc, circle.R * circle.R

    def f_scalar(x: float) -> float:
        d = x - xc
        return ground.y_top_scalar(x) - (yc - np.sqrt(max(0.0, R2 - d * d)))

    def refine(x_in: float, x_out: float) -> float:
        lo, hi = x_in, x_out
        lo_in = f_scalar(lo) > 0.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if (f_scalar(mid) > 0.0) == lo_in:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    if _kernels.HAVE_NUMBA:
        # compiled bisection, the same steps (29 Nov 2026)
        gxs, gys = ground.surface[:, 0], ground.surface[:, 1]

        def refine(x_in: float, x_out: float) -> float:  # noqa: F811
            return _kernels.refine_crossing(gxs, gys, float(xc), float(yc), float(R2),
                                            x_in, x_out)

    x_entry = float(xs[best_i])
    if best_i > 0:
        x_entry = refine(x_entry, float(xs[best_i - 1]))
    x_exit = float(xs[best_j])
    if best_j < n - 1:
        x_exit = refine(x_exit, float(xs[best_j + 1]))
    if x_exit - x_entry <= 1e-9:
        return None
    return x_entry, x_exit


def circle_ground_runs(ground: Ground, circle: Circle, n_scan: int = 200
                       ) -> list[tuple[float, float]]:
    """Every x-interval where the circle's lower arc lies below the ground
    (each run a separate sliding mass), with exact ends; the same scan and
    end checks as :func:`circle_ground_interval`, which returns only the
    longest run.  A circle that meets the ground four times (wall toe and
    crest, #087-1; slope face and ground beyond the toe, #072) has two runs
    (1 Dec 2026)."""
    x_a = max(circle.xc - circle.R, ground.x_min)
    x_b = min(circle.xc + circle.R, ground.x_max)
    if x_b <= x_a:
        return []
    xs = np.linspace(x_a, x_b, n_scan)
    sv = ground.surface[:, 0]
    sv = sv[(sv > x_a) & (sv < x_b)]
    if sv.size:
        xs = np.union1d(xs, sv)
    f = ground.y_top(xs) - circle.y_lower(xs)
    inside = f > 0.0
    n = inside.size
    xc, yc, R2 = circle.xc, circle.yc, circle.R * circle.R
    tol_end = 1e-6 * max(1.0, circle.R)

    def f_scalar(x: float) -> float:
        d = x - xc
        return ground.y_top_scalar(x) - (yc - np.sqrt(max(0.0, R2 - d * d)))

    def refine(x_in: float, x_out: float) -> float:
        lo, hi = x_in, x_out
        lo_in = f_scalar(lo) > 0.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if (f_scalar(mid) > 0.0) == lo_in:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    runs = []
    i = 0
    while i < n:
        if not inside[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and inside[j + 1]:
            j += 1
        # the arc must leave the soil through the ground at both ends
        bad = not getattr(ground, "reverse_curvature", False) and (
            (i == 0 and circle.xc - circle.R > ground.x_min and f[0] > tol_end) or
            (j == n - 1 and circle.xc + circle.R < ground.x_max and f[-1] > tol_end))
        # A run cut off by the side of the model (the arc still below the
        # ground where it leaves the External Boundary laterally) is not a
        # mass bounded by the ground surface and the slip surface: rejected.
        # Before this the evaluator analysed such slivers beside the real
        # run: #070 (x 0 to 0.014 ft) gave F = 0.07 against Slide's 1.60,
        # #082 (x 140 to 200) 1.11 against 1.53 (1 Dec 2026).  A circle with
        # a single run is still analysed via circle_ground_interval.
        bad = bad or (i == 0 and circle.xc - circle.R <= ground.x_min and f[0] > tol_end) \
            or (j == n - 1 and circle.xc + circle.R >= ground.x_max and f[-1] > tol_end)
        if not bad:
            xe = float(xs[i]) if i == 0 else refine(float(xs[i]), float(xs[i - 1]))
            xx = float(xs[j]) if j == n - 1 else refine(float(xs[j]), float(xs[j + 1]))
            if xx - xe > 1e-9:
                runs.append((xe, xx))
        i = j + 1
    return runs


def split_at_touch_points(ground: Ground, circle, interval: tuple[float, float],
                          rel_tol: float = 1e-7) -> list[tuple[float, float]]:
    """Split a slip-surface interval where the arc touches the ground surface.

    A circle through a vertex of the ground surface can stay below the
    surface on both sides of it: a focus point at a wall toe or slope corner
    (#059, a 20 ft tieback wall with the focus at its toe).  The soil above
    the arc then forms two bodies that meet only at that point; each is a
    separate sliding mass with its own slip surface (adopted 1 Dec 2026).
    Whether the ground at the vertex is just above or just below the arc is
    round-off, so before this the result depended on it: the whole arc was
    taken (F = 3.78 on Slide's critical #059 circle against Slide's 0.582 on
    the piece above the toe).  :func:`circle_ground_interval` returns one run
    of the arc below the ground; if that run ends at a touch vertex, the run
    on the other side of the vertex is found too.  A touch vertex is a
    surface vertex on the arc within ``rel_tol`` times the model's extent.  A piece that does not
    end on the ground surface (it ends in soil at the end of the lower
    half-circle or at the model's side) is not a mechanism and is dropped.
    Returns the pieces in x order (``[interval]`` if there is no touch vertex).
    """
    R = float(getattr(circle, "R", 0.0))
    if R <= 0.0:
        return [interval]
    vx, vy = ground.surface[:, 0], ground.surface[:, 1]
    # tolerance from the model's size, not the radius: with R = 51 000 ft a
    # 2.6 mm gap below a vertex passed as a touch (1e-7 R = 5 mm) and the
    # split-off lens (0.1 ft2) gave F = 0.24 (Slope Search on #072, 1 Dec 2026)
    tol = rel_tol * max(1.0, float(np.ptp(vx)), float(np.ptp(vy)))
    x_lo = max(circle.xc - R, ground.x_min)
    x_hi = min(circle.xc + R, ground.x_max)

    def touch(x: float) -> float | None:
        """x of a surface vertex within tol of x that lies on the arc."""
        k = np.nonzero(np.abs(vx - x) <= tol)[0]
        for i in k:
            if abs(float(circle.y_lower(float(vx[i]))) - vy[i]) <= tol:
                return float(vx[i])
        return None

    def f(x: float) -> float:
        return float(ground.y_top_scalar(x) - circle.y_lower(float(x)))

    def run_from(x0: float, step: int) -> float | None:
        """Other end of the run of soil above the arc starting at x0."""
        end = x_hi if step > 0 else x_lo
        if (end - x0) * step <= tol:
            return None
        xs = np.linspace(x0, end, 201)[1:]
        sv = vx[(vx - x0) * step > tol]
        sv = sv[(end - sv) * step > 0]
        xs = np.unique(np.concatenate([xs, sv]))
        if step < 0:
            xs = xs[::-1]
        fx = np.array([f(x) for x in xs])
        if fx[0] <= 0.0:
            return None
        out = np.nonzero(fx <= 0.0)[0]
        if out.size == 0:
            return None             # ends in soil (half-circle end or model side)
        lo, hi = float(xs[out[0] - 1]), float(xs[out[0]])
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    xa, xb = interval
    pieces = [(xa, xb)]
    for _ in range(4):              # extend across touch vertices at the ends
        a, b = pieces[0][0], pieces[-1][1]
        grown = False
        # piece ends are snapped to the touched vertex: an end a round-off
        # distance beside it leaves a sliver slice (Spencer failed on #059)
        tb = touch(b)
        if tb is not None:
            e = run_from(tb, +1)
            if e is not None and e - tb > tol:
                pieces[-1] = (pieces[-1][0], tb)
                pieces.append((tb, e)); grown = True
        ta = touch(a)
        if ta is not None:
            e = run_from(ta, -1)
            if e is not None and ta - e > tol:
                pieces[0] = (ta, pieces[0][1])
                pieces.insert(0, (e, ta)); grown = True
        if not grown:
            break
    out = []
    for a, b in pieces:             # and split at touch vertices inside a run
        cut = [float(x) for x, y in zip(vx, vy)
               if a + tol < x < b - tol and abs(float(circle.y_lower(float(x))) - y) <= tol]
        edges = [a] + sorted(set(cut)) + [b]
        out += [(p, q) for p, q in zip(edges[:-1], edges[1:]) if q - p > tol]
    return out


def lower_boundary(ring: np.ndarray) -> np.ndarray:
    """Lower edge of a closed boundary polygon, as a polyline y(x).

    At every vertex abscissa the lowest point of the polygon on that vertical
    is taken; between two consecutive vertex abscissae the lower edge is a
    single polygon edge, hence linear.  (Used for composite surfaces, which
    conform to "the lower edge of the External Boundary".)"""
    P = np.asarray(ring, dtype=float)
    n = P.shape[0]
    xs = np.unique(P[:, 0])
    ys = np.full(xs.shape, np.inf)
    for i in range(n):
        (ax, ay), (bx, by) = P[i], P[(i + 1) % n]
        lo, hi = min(ax, bx), max(ax, bx)
        sel = (xs >= lo) & (xs <= hi)
        if not np.any(sel):
            continue
        if ax == bx:
            ys[sel] = np.minimum(ys[sel], min(ay, by))
        else:
            yy = ay + (by - ay) * (xs[sel] - ax) / (bx - ax)
            ys[sel] = np.minimum(ys[sel], yy)
    return np.column_stack([xs, ys])


@dataclass
class CompositeSurface:
    """Circle that conforms to the lower edge of the External Boundary.

    Slide User's Guide, Composite Surfaces Tutorial (pp. 83-84): with the
    Composite Surfaces option, "circular surfaces which extend past the lower
    limits of the External Boundary, will automatically conform to the shape
    of the External Boundary, between the two circle intersection points along
    the lower edge of the boundary", and "the material strength used for each
    slice along the linear portions of the composite surface, will be the
    strength of the material immediately above each slice base".  So
    ``y(x) = max(circle(x), bottom(x))``.  Moments are taken about the circle
    centre (``xc, yc``) with each slice's own lever arms
    (``lem.general_arms``).
    """

    circle: Circle
    bottom: np.ndarray            # lower boundary polyline, x increasing
    composite: bool = True
    #: moments about (xc, yc) with general lever arms (lem.general_arms)
    general: bool = True

    @property
    def xc(self) -> float:
        return self.circle.xc

    @property
    def yc(self) -> float:
        return self.circle.yc

    @property
    def R(self) -> float:
        return self.circle.R

    def y_bottom(self, x):
        return np.interp(np.asarray(x, dtype=float), self.bottom[:, 0], self.bottom[:, 1])

    def y_lower(self, x):
        x = np.asarray(x, dtype=float)
        return np.maximum(self.circle.y_lower(x), self.y_bottom(x))

    def is_composite(self, x0: float, x1: float) -> bool:
        """Does the circle go below the lower boundary within [x0, x1]?"""
        xs = np.linspace(x0, x1, 401)
        return bool(np.any(self.circle.y_lower(xs) < self.y_bottom(xs) - 1e-9))

    def kinks(self, x0: float, x1: float) -> list[float]:
        """x of the points where the surface changes from arc to boundary and
        of the boundary vertices on the conforming part (slice edges there)."""
        out = []
        bx = self.bottom[:, 0]
        for v in bx[(bx > x0) & (bx < x1)]:
            if self.circle.y_lower(v) < self.y_bottom(v) + 1e-9:
                out.append(float(v))
        xs = np.linspace(x0, x1, 801)
        f = self.circle.y_lower(xs) - self.y_bottom(xs)
        for i in np.nonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)[0]:
            a, b, fa = xs[i], xs[i + 1], f[i]
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = float(self.circle.y_lower(m) - self.y_bottom(m))
                if fa * fm <= 0.0:
                    b = m
                else:
                    a, fa = m, fm
            out.append(0.5 * (a + b))
        return sorted(out)


@dataclass
class GeneralSurface:
    """A non-circular slip surface with a moment point, for the methods that
    take moments (lem.general_arms).

    Spencer and GLE satisfy force and moment equilibrium, so their factor of
    safety does not depend on the moment point (checked in
    tests/test_composite.py); any point may be used.  Bishop and Fellenius do
    depend on it: Slide2 uses the model's axis point if one is defined ("Add
    Axis"), otherwise one it computes for each surface by a rule the help does
    not give.  ``axis_defined`` marks a point taken from the model.
    """

    surface: object               # PolylineSurface (or anything with y_lower)
    xc: float
    yc: float
    R: float                      # length scale of the moment residual
    axis_defined: bool = False
    #: where the axis came from: "model" (Add Axis) or "observed automatic
    #: axis" (run_slim_batch.auto_axis, an observed, undocumented rule)
    axis_source: str = "model"
    general: bool = True
    composite: bool = False

    def y_lower(self, x):
        return self.surface.y_lower(x)

    def __getattr__(self, name):
        if name == "surface":            # not yet set (copy / unpickling)
            raise AttributeError(name)
        return getattr(self.surface, name)


def arc_above_base(ground: Ground, circle: Circle, x0: float, x1: float) -> bool:
    """True when the whole arc within [x0, x1] stays above the domain base.

    The lower arc is unimodal on any interval: its minimum is at the point
    closest to the circle centre, so this check is exact, not sampled.
    """
    xc = min(max(circle.xc, x0), x1)
    if not bool(circle.y_lower(xc) >= ground.base_y - 1e-9):
        return False
    B = getattr(ground, "bottom", None)
    if B is None or len(B) < 2:
        return True
    # Lower edge of the External Boundary, not only its lowest point (1 Dec
    # 2026, #020: base inclined from (0, 0) to (150, 15); circles reaching
    # below it were accepted, Slide rejects them with code -103, "slip
    # surface / non-slope External Boundary intersections").  On each bottom
    # segment the arc minus the line is convex in x, so its minimum is where
    # the arc's slope equals the segment's (or at an end of the overlap).
    tol = 1e-9 * max(1.0, float(np.ptp(B[:, 0])))
    R, cx = circle.R, circle.xc
    for (ax, ay), (bx, by) in zip(B[:-1], B[1:]):
        lo, hi = max(min(ax, bx), x0), min(max(ax, bx), x1)
        if hi < lo or bx == ax:
            continue
        m = (by - ay) / (bx - ax)
        xs = [lo, hi, min(max(cx + m * R / np.sqrt(1.0 + m * m), lo), hi)]
        for x in xs:
            if circle.y_lower(x) < ay + m * (x - ax) - tol:
                return False
    return True


def arc_ends_above_ground(ground: Ground, circle: Circle) -> bool:
    """True when both ends of the circle lie above the modelled ground.

    A physically admissible circular mechanism emerges from the ground at two
    points, so the circle's own extreme points ``x = xc -/+ R`` must sit above
    the ground surface and inside the modelled x-range.  Without this test the
    search happily reports slivers of circle clipped by the domain edge, whose
    factor of safety is meaningless.
    """
    xl, xr = circle.xc - circle.R, circle.xc + circle.R
    if xl <= ground.x_min + 1e-9 or xr >= ground.x_max - 1e-9:
        return False
    return bool(circle.yc > ground.y_top(xl) and circle.yc > ground.y_top(xr))


def ponded_length(ground: "Ground", tol: float = 1e-3, n: int = 4001) -> float:
    """Horizontal length over which the water table lies above the ground surface.

    Water standing on the slope (a reservoir or ponded water) loads the ground
    surface with its weight.  This engine does not apply that load: the pore
    pressure on a slice base would be taken from the high water level while the
    stabilising water weight above the slice is missing, which biases the
    factor of safety low.  Callers use this to refuse such models.
    """
    if getattr(ground, "phreatic", None) is None:
        return 0.0
    xs = np.linspace(ground.x_min, ground.x_max, n)
    over = np.asarray(ground.y_water(xs), dtype=float) - np.asarray(ground.y_top(xs), dtype=float)
    wet = np.isfinite(over) & (over > tol)
    return float(wet.sum() * (xs[1] - xs[0]))


def crosses_excluded(ground: "Ground", x: np.ndarray, y_base: np.ndarray,
                     lift: float = 1e-4) -> bool:
    """True if any slice base midpoint lies inside an infinite-strength region.

    The test point is lifted by ``lift`` (m) so that a base running exactly
    along the top of the excluded zone counts as outside it.
    """
    flags = [r.excluded for r in ground.regions]
    if not any(flags):
        return False
    idx = ground.material_at(np.asarray(x, float), np.asarray(y_base, float) + lift)
    return bool(any(flags[i] for i in idx if i >= 0))
