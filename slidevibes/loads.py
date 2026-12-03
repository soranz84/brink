"""External loads on the ground surface: point (line) loads and distributed loads.

Slide stores them in the model's ``forces`` section::

    type: 1 x1: 12 y1: 8 angle: 270 load: 13.2          # point / line load
    type: 0 x1: 23 y1: 27.75 x2: 43 y2: 27.75 angle: 270 load: 20 load2: 20

``type: 0`` is a distributed load between (x1, y1) and (x2, y2), with intensity
``load`` at the first end ramping linearly to ``load2`` at the second (a
trapezium; equal values are a uniform load).  ``type: 1`` is a concentrated load
at (x1, y1).  ``angle`` is the direction the load points, in degrees measured
from +x counter-clockwise: 270 is straight down, which is the usual case.

The load is a force per metre of slope width.  It enters the solvers exactly like
any other external force: its vertical component joins the slice weight (so it
changes the base normal, and hence the friction), its horizontal component enters
the force balance and the moment about a circle centre.  Ignoring these loads is
not a small omission -- on Verification Problem #48 the 13.2 kN/m shotcrete plate
is a load on the wall crest, and leaving it out biases the factor of safety in a
way that varies with the trial surface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


@dataclass
class DistributedLoad:
    """A trapezoidal surface load between two points."""

    x1: float
    y1: float
    x2: float
    y2: float
    q1: float          # kN/m at the (x1, y1) end
    q2: float          # kN/m at the (x2, y2) end
    angle_deg: float = 270.0

    @property
    def x_lo(self) -> float:
        return min(self.x1, self.x2)

    @property
    def x_hi(self) -> float:
        return max(self.x1, self.x2)

    def intensity(self, x: np.ndarray) -> np.ndarray:
        """Load intensity at ``x`` (linear between the ends, 0 outside)."""
        x = np.asarray(x, dtype=float)
        if self.x_hi - self.x_lo <= 1e-12:
            return np.zeros(x.shape)
        t = (x - self.x1) / (self.x2 - self.x1)
        return np.where((x >= self.x_lo) & (x <= self.x_hi),
                        self.q1 + (self.q2 - self.q1) * t, 0.0)

    def resultant(self) -> tuple[float, float, float]:
        """``(|F|, x_centroid, y_centroid)`` of the whole load."""
        L = float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))
        F = 0.5 * (self.q1 + self.q2) * L
        # centroid along the base line, weighted by the trapezium
        if abs(self.q1 + self.q2) <= 1e-12:
            t = 0.5
        else:
            t = (self.q1 + 2.0 * self.q2) / (3.0 * (self.q1 + self.q2))
        xc = self.x1 + t * (self.x2 - self.x1)
        yc = self.y1 + t * (self.y2 - self.y1)
        return F, xc, yc

    def unit(self) -> tuple[float, float]:
        a = np.radians(self.angle_deg)
        return float(np.cos(a)), float(np.sin(a))


def read_loads(model) -> tuple[list, list[DistributedLoad]]:
    """Return ``(point_loads, distributed_loads)`` from a parsed model.

    Point loads are returned as :class:`slidevibes.lem.PointLoad` objects so the
    existing machinery carries them unchanged.
    """
    from .lem import PointLoad

    points: list[PointLoad] = []
    distributed: list[DistributedLoad] = []
    for line in model.raw_sections.get("forces", []):
        s = line.strip()
        if not s:
            continue
        # the format is "key: value" separated by spaces, so pairs are matched
        # by regex rather than by splitting on ':'
        d = dict(re.findall(r"(\w+):\s*([-\d.eE+]+)", s))
        try:
            kind = int(float(d.get("type", "0")))
            ang = float(d.get("angle", "270") or 270.0)
            q1 = float(d.get("load", "0") or 0.0)
            q2 = float(d.get("load2", d.get("load", "0")) or q1)
        except (TypeError, ValueError):
            continue
        if kind == 1:
            try:
                x = float(d["x1"]); y = float(d["y1"])
            except KeyError:
                continue
            a = np.radians(ang)
            points.append(PointLoad(fx=q1 * np.cos(a), fy=q1 * np.sin(a), x=x, y=y))
        else:
            try:
                x1 = float(d["x1"]); y1 = float(d["y1"])
                x2 = float(d["x2"]); y2 = float(d["y2"])
            except KeyError:
                continue
            distributed.append(DistributedLoad(x1, y1, x2, y2, q1, q2, ang))
    return points, distributed
