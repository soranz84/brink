"""Planar (single-plane) failure of a reinforced wall: the angle sweep.

The reinforced-wall problems in the verification set (#30--32, 47, 85--94) are
not circular: their mechanism is a straight failure plane through the toe of the
wall, and the published factor of safety is the minimum over a swept plane
inclination (for #48 the manual tabulates the value at six angles, 45 to 70
degrees).

This module reproduces that mechanism:

* the **pivot** is the toe -- the lower end of the steepest segment of the
  ground surface;
* the plane is swept from the pivot at inclinations ``theta`` in the up-slope
  direction until it daylights on the ground surface;
* each candidate is a two-point :class:`~slidevibes.geometry.PolylineSurface`,
  sliced and analysed by Janbu (force equilibrium, which is exact for any
  surface), with the reinforcement resolved at the slip-surface crossing.

Only Janbu is reported.  Bishop and Fellenius take moments about a centre that a
plane does not have, and Spencer/GLE in this engine use the circular moment
equation, so none of them is meaningful here and none is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from slidevibes.geometry import Ground, PolylineSurface
from slidevibes.lem import (build_slices, janbu_corrected, janbu_simplified,
                            surface_ground_interval)
from slidevibes.reinforcement import apply_supports, resolve


@dataclass
class WedgeResult:
    theta_deg: float
    pivot: tuple[float, float]
    exit: tuple[float, float]
    janbu: float
    janbu_simplified: float
    f0: float
    n_supports: int
    force: float


def toe_of(ground: Ground) -> tuple[float, float]:
    """The toe: the lower end of the steepest segment of the ground surface."""
    s = ground.surface
    dy = np.diff(s[:, 1])
    dx = np.diff(s[:, 0])
    slope = dy / dx
    k = int(np.argmax(np.abs(slope)))
    if slope[k] < 0:       # descends to the right
        return (float(s[k + 1, 0]), float(s[k + 1, 1]))
    return (float(s[k, 0]), float(s[k, 1]))


def _daylight(ground: Ground, pivot, theta_deg: float, upslope_sign: float,
              max_len: float):
    """March from the pivot along the plane until it leaves the soil."""
    th = np.radians(theta_deg)
    d = np.array([upslope_sign * np.cos(th), np.sin(th)])
    lo, hi = 0.0, 1e-3
    for _ in range(80):
        p = np.array(pivot) + hi * d
        g = float(ground.y_top(np.array([p[0]]))[0])
        if p[1] >= g or p[1] <= ground.base_y or p[0] <= ground.x_min or p[0] >= ground.x_max:
            break
        lo, hi = hi, hi * 1.6
        if hi > max_len:
            return None
    else:
        return None

    def out(t):
        p = np.array(pivot) + t * d
        if p[0] <= ground.x_min or p[0] >= ground.x_max:
            return True
        g = float(ground.y_top(np.array([p[0]]))[0])
        return p[1] >= g or p[1] <= ground.base_y

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if out(mid):
            hi = mid
        else:
            lo = mid
    p = np.array(pivot) + lo * d
    return (float(p[0]), float(p[1]))


def sweep(ground: Ground, supports=None, angles=None, n_slices: int = 25,
          pivot=None, min_len: float = 0.5, points=None,
          distributed=None) -> list[WedgeResult]:
    """Evaluate every plane inclination and return the list of results."""
    if pivot is None:
        pivot = toe_of(ground)
    # the plane runs up-slope: opposite the direction the ground descends
    upslope = -ground.slide_sign
    span = float(ground.surface[:, 0].max() - ground.surface[:, 0].min())
    height = float(ground.surface[:, 1].max() - ground.surface[:, 1].min())
    max_len = 3.0 * float(np.hypot(span, max(height, 1e-6)))

    if angles is None:
        angles = np.arange(20.0, 86.0, 1.0)

    out: list[WedgeResult] = []
    for th in angles:
        end = _daylight(ground, pivot, float(th), upslope, max_len)
        if end is None:
            continue
        if np.hypot(end[0] - pivot[0], end[1] - pivot[1]) < min_len:
            continue
        pts = np.array([pivot, end], dtype=float)
        pts = pts[np.argsort(pts[:, 0])]
        if np.any(np.diff(pts[:, 0]) <= 1e-9):
            continue
        surf = PolylineSurface(pts)
        iv = surface_ground_interval(ground, surf)
        if iv is None:
            continue
        sl = build_slices(ground, surf, n_slices=n_slices, interval=iv)
        if sl is None:
            continue
        res = resolve(supports, surf, ground) if supports else []
        sl, loads = apply_supports(sl, res, surf, ground.slide_sign)
        if points:
            loads += list(points)          # external point loads (e.g. a facing plate)
        loads = loads or None
        jc, f0, _d, _L = janbu_corrected(sl, surf, loads=loads, distributed=distributed)
        js = janbu_simplified(sl, loads=loads, distributed=distributed)
        if not np.isfinite(jc):
            continue
        out.append(WedgeResult(
            theta_deg=float(th), pivot=pivot, exit=end,
            janbu=float(jc), janbu_simplified=float(js), f0=float(f0),
            n_supports=len(res), force=float(sum(r.force for r in res))))
    return out


def best(results: list[WedgeResult]) -> WedgeResult | None:
    ok = [r for r in results if np.isfinite(r.janbu)]
    return min(ok, key=lambda r: r.janbu) if ok else None
