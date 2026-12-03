"""Pore pressure from a grid of scattered water-pressure points.

Slide2 help, "Water Pressure Grid", "Groundwater Method" and "Interpolation
Method" (rocscience.com/help/slide2, read 29 Nov 2026):

* each grid point carries a total head, a pressure head or a pore pressure;
  the pore pressure is ``gamma_w * (H - y)``, ``gamma_w * p`` or the value;
* the value at a point is interpolated from the grid by the model's method:

  - **Thin Plate Spline** (Franke 1985): the smooth surface through all data
    points, ``f(x, y) = a0 + a1 x + a2 y + sum_i w_i r_i^2 ln r_i`` with
    ``sum w_i = sum w_i x_i = sum w_i y_i = 0``;
  - **TIN Triangulation**: Delaunay triangulation of the points, linear
    interpolation on the triangle containing the point; outside the convex
    hull the secondary method is used;
  - secondary method: **Local Thin Plate Spline** (the thin plate spline
    through the 10 points closest to the sample point; all points if fewer
    than 10), and if that fails, **Inverse Distance**
    ``F(P) = sum(F_i / |P - P_i|^2) / sum(1 / |P - P_i|^2)``;

* negative interpolated pore pressures are set to zero, and so is the pore
  pressure above a water table when one is defined (``Ground``);
* when the model also has a water table, the water table is a line of zero
  pore pressure *inside* the interpolation: zero-pressure points are added
  along it (``water_table_points``).  This is NOT stated in the Slide2 help;
  it reproduces Slide's own slice pore pressures on its #12 critical circle
  (30 slices, max |difference| 0.09 kPa for any point spacing <= 1 m, against
  24 kPa without it; progress report 2026-11-29e) and was adopted by the
  project owner on 29 Nov 2026.

Only the two methods the verification models use are implemented; the
model-file codes (``interp: 0`` thin plate spline, ``interp: 3`` TIN) are
identified from the manual's own statements for problems #10-#13.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay, cKDTree

#: model-file ``interp`` code -> method (see module docstring)
INTERP_CODES = {0: "thin_plate_spline", 3: "tin"}


def _tps_kernel(r: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        k = r * r * np.log(r)
    return np.where(r > 0.0, k, 0.0)


class ThinPlateSpline:
    """Exact thin-plate spline interpolant through scattered 2-D data."""

    def __init__(self, pts: np.ndarray, vals: np.ndarray):
        pts = np.asarray(pts, dtype=float)
        vals = np.asarray(vals, dtype=float)
        n = pts.shape[0]
        # shift to the centroid for conditioning (the interpolant is unchanged)
        self.origin = pts.mean(axis=0)
        p = pts - self.origin
        r = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        A = np.zeros((n + 3, n + 3))
        A[:n, :n] = _tps_kernel(r)
        P = np.column_stack([np.ones(n), p])
        A[:n, n:] = P
        A[n:, :n] = P.T
        rhs = np.concatenate([vals, np.zeros(3)])
        sol = np.linalg.solve(A, rhs)            # LinAlgError if singular
        self.p, self.w, self.a = p, sol[:n], sol[n:]

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        q = np.column_stack([np.ravel(x) - self.origin[0], np.ravel(y) - self.origin[1]])
        r = np.hypot(q[:, None, 0] - self.p[None, :, 0], q[:, None, 1] - self.p[None, :, 1])
        return _tps_kernel(r) @ self.w + self.a[0] + q @ self.a[1:]


def inverse_distance(pts, vals, x, y) -> np.ndarray:
    d2 = (np.ravel(x)[:, None] - pts[None, :, 0]) ** 2 + (np.ravel(y)[:, None] - pts[None, :, 1]) ** 2
    out = np.empty(d2.shape[0])
    for k in range(d2.shape[0]):
        hit = d2[k] == 0.0
        if np.any(hit):
            out[k] = vals[hit][0]
        else:
            w = 1.0 / d2[k]
            out[k] = float(np.sum(w * vals) / np.sum(w))
    return out


#: spacing of the zero-pressure points along the water table, as a fraction
#: of its horizontal span (Slide's #12 pore pressures are reproduced for any
#: spacing of 1 m or less there; 1/100 of the 40 m span is 0.4 m)
WATER_TABLE_POINT_FRACTION = 0.01


def water_table_points(line: np.ndarray, kind: str) -> np.ndarray:
    """(x, y, value) points of zero pore pressure along a water-table polyline:
    every vertex and points at ``WATER_TABLE_POINT_FRACTION`` of the span in
    between.  Value 0 for pore pressure / pressure head grids, the elevation
    for a total-head grid."""
    line = np.asarray(line, dtype=float)
    span = float(line[:, 0].max() - line[:, 0].min())
    h = max(WATER_TABLE_POINT_FRACTION * span, 1e-9)
    pts = [line[0]]
    for a, b in zip(line[:-1], line[1:]):
        L = float(np.hypot(*(b - a)))
        n = max(1, int(np.ceil(L / h)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * (k / n))
    xy = np.array(pts)
    val = xy[:, 1].copy() if kind == "total head" else np.zeros(len(xy))
    return np.column_stack([xy, val])


class PoreGrid:
    """Pore pressure interpolated from a water-pressure grid.

    ``kind``: 'pore pressure' | 'total head' | 'pressure head';
    ``method``: 'thin_plate_spline' | 'tin'.
    """

    def __init__(self, points, kind: str, method: str, gamma_w: float,
                 water_table: np.ndarray | None = None):
        a = np.asarray(points, dtype=float)
        if water_table is not None:
            wt = water_table_points(water_table, kind)
            # a water-table point on top of a grid point would make the
            # interpolant singular; the grid point is kept
            d = np.min(np.hypot(wt[:, None, 0] - a[None, :, 0],
                                wt[:, None, 1] - a[None, :, 1]), axis=1)
            a = np.vstack([a, wt[d > 1e-9]])
        if a.ndim != 2 or a.shape[1] != 3 or a.shape[0] < 3:
            raise ValueError("a water-pressure grid needs at least 3 (x, y, value) points")
        # duplicate points (same x, y) make every interpolant singular
        _, first = np.unique(np.round(a[:, :2], 12), axis=0, return_index=True)
        if first.size != a.shape[0]:
            raise ValueError("water-pressure grid has repeated points")
        self.pts, self.vals = a[:, :2], a[:, 2]
        self.kind, self.method, self.gamma_w = kind, method, float(gamma_w)
        if kind not in ("pore pressure", "total head", "pressure head"):
            raise ValueError(f"unknown water-pressure grid type {kind!r}")
        if method == "thin_plate_spline":
            self._tps = ThinPlateSpline(self.pts, self.vals)
        elif method == "tin":
            self._tri = Delaunay(self.pts)
            self._tree = cKDTree(self.pts)
        else:
            raise ValueError(f"interpolation method {method!r} not implemented")

    # -- interpolation of the grid value ------------------------------------
    def value(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        if self.method == "thin_plate_spline":
            return self._tps(x, y)
        q = np.column_stack([x, y])
        simplex = self._tri.find_simplex(q)
        out = np.empty(x.size)
        inside = simplex >= 0
        if np.any(inside):
            T = self._tri.transform[simplex[inside]]
            b = np.einsum("ijk,ik->ij", T[:, :2, :], q[inside] - T[:, 2, :])
            bary = np.column_stack([b, 1.0 - b.sum(axis=1)])
            verts = self._tri.simplices[simplex[inside]]
            out[inside] = np.sum(bary * self.vals[verts], axis=1)
        for k in np.flatnonzero(~inside):
            out[k] = self._secondary(x[k], y[k])
        return out

    def _secondary(self, x: float, y: float) -> float:
        """Local thin plate spline (10 closest points), else inverse distance."""
        n = min(10, self.pts.shape[0])
        _, idx = self._tree.query([x, y], k=n)
        idx = np.atleast_1d(idx)
        try:
            return float(ThinPlateSpline(self.pts[idx], self.vals[idx])(
                np.array([x]), np.array([y]))[0])
        except np.linalg.LinAlgError:
            return float(inverse_distance(self.pts, self.vals, np.array([x]), np.array([y]))[0])

    # -- pore pressure -------------------------------------------------------
    def pore_pressure(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Pore pressure at (x, y), negative values set to zero."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        v = self.value(x, y)
        if self.kind == "total head":
            u = self.gamma_w * (v - y)
        elif self.kind == "pressure head":
            u = self.gamma_w * v
        else:
            u = v
        return np.maximum(u, 0.0)
