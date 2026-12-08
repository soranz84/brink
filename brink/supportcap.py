"""Capacities of two support types documented by hand calculations in the
Slide2 Slope Stability Verification Manual (Rocscience 2022):

* the helical anchor (problem #111, after Perko 2009), and
* the retaining wall with an equivalent-fluid-pressure (EFP) profile
  (problem #110).

Neither is wired into brink's slope analyses or input format yet; these are
the capacity calculations themselves, verified against the manual's hand
calculations (tests/test_supportcap.py, report/overview "Hand calculations").

Helical anchor (manual 111.4)
-----------------------------
Shear strength of the soil along the anchor: tau = c + q' tan(phi).
Helix bearing: A (1.3 c N_c + q' N_q), A = pi/4 (d_a^2 - d_shaft^2),
N_q = exp(pi tan phi) tan^2(45 + phi/2), N_c = (N_q - 1) cot(phi).
At the point where the slip surface crosses the anchor:

* pullout uses the n helices beyond the slip surface (in the stable soil),
  h = distance from the crossing to the nearest of them:
  shallow  P_us = tau pi d_a (h + (n - 1) s),
  cylinder P_uc = tau pi d_a (n - 1) s + bearing,
  bearing  P_ub = n bearing;  no helix beyond: no capacity;
* stripping uses the helices inside the sliding mass in the same way, each
  value plus the head-assembly capacity H; no helix inside: H (Table 111.1);
* tensile: T.
A helix exactly at the crossing belongs to neither side (Table 111.1, rows
3, 4 and 5 m).  Per metre run each is divided by the out-of-plane spacing S;
the applied force is the smallest of min(pullout), T and min(stripping).

Units: kN, m, kPa (any consistent set).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class HelicalCapacity:
    pullout: dict          # {"shallow", "individual_bearing", "cylindrical_shear"}
    stripping: dict
    tensile: float
    applied: float
    mode: str              # "pullout", "tensile" or "stripping"
    tau: float
    helix_area: float
    Nq: float
    Nc: float


def helical_capacity(s_cross: float, helices, d_helix: float, d_shaft: float,
                     c: float, phi_deg: float, q: float, head_capacity: float,
                     tensile: float, spacing_out_of_plane: float = 1.0,
                     helix_spacing: float | None = None, tol: float = 1e-9) -> HelicalCapacity:
    """Capacity of a helical anchor where the slip surface crosses it.

    ``s_cross`` and ``helices`` are distances along the anchor from its head
    (the head is inside the sliding mass, the far end in the stable soil).
    ``q``: effective normal stress at the anchor (kPa).  ``helix_spacing``:
    the spacing s of the formulas (default: the spacing of ``helices``)."""
    hel = np.sort(np.asarray(helices, dtype=float))
    if helix_spacing is None:
        helix_spacing = float(np.diff(hel).mean()) if hel.size > 1 else 0.0
    phi = math.radians(phi_deg)
    tau = c + q * math.tan(phi)
    A = math.pi / 4.0 * (d_helix ** 2 - d_shaft ** 2)
    Nq = math.exp(math.pi * math.tan(phi)) * math.tan(math.radians(45.0 + phi_deg / 2.0)) ** 2
    Nc = (Nq - 1.0) / math.tan(phi) if phi > 0 else 5.14
    bearing = A * (1.3 * c * Nc + q * Nq)

    def modes(n, h, extra):
        if n == 0:
            return {"shallow": extra, "individual_bearing": extra, "cylindrical_shear": extra}
        return {"shallow": tau * math.pi * d_helix * (h + (n - 1) * helix_spacing) + extra,
                "individual_bearing": n * bearing + extra,
                "cylindrical_shear": tau * math.pi * d_helix * (n - 1) * helix_spacing + bearing + extra}

    beyond = hel[hel > s_cross + tol]
    inside = hel[hel < s_cross - tol]
    pull = modes(beyond.size, (beyond.min() - s_cross) if beyond.size else 0.0, 0.0)
    strip = modes(inside.size, (s_cross - inside.max()) if inside.size else 0.0, head_capacity)
    S = spacing_out_of_plane
    F1 = min(pull.values()) / S
    F2 = tensile / S
    F3 = min(strip.values()) / S
    applied = min(F1, F2, F3)
    mode = "pullout" if applied == F1 else ("tensile" if applied == F2 else "stripping")
    return HelicalCapacity({k: v / S for k, v in pull.items()}, {k: v / S for k, v in strip.items()},
                           F2, applied, mode, tau, A, Nq, Nc)


def efp_wall_force(height: float, rel_depth, pressure) -> tuple[float, float]:
    """Resultant (force per metre run) and its depth below the top of the
    wall of an equivalent-fluid-pressure profile: ``pressure`` at the
    relative depths ``rel_depth`` (0 = top, 1 = bottom), linear in between
    (manual #110: the support force equals the area of the pressure
    profile)."""
    z = np.asarray(rel_depth, dtype=float) * height
    p = np.asarray(pressure, dtype=float)
    if np.any(np.diff(z) <= 0):
        raise ValueError("relative depths must increase from 0 (top) to 1 (bottom)")
    seg = 0.5 * (p[:-1] + p[1:]) * np.diff(z)
    # centroid of each trapezoid
    zc = z[:-1] + np.diff(z) * (p[:-1] + 2 * p[1:]) / (3 * np.maximum(p[:-1] + p[1:], 1e-300))
    P = float(seg.sum())
    return P, float((seg * zc).sum() / P) if P > 0 else 0.0
