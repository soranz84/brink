"""Mirror symmetry of horizontal forces, and water standing on the slope.

1. A slope and its mirror image must give the same factor of safety, with
   every kind of horizontal force (pseudo-static seismic, a horizontal point
   load, water on the slope).  Until 27 Nov 2026 the moment methods applied
   horizontal forces with the wrong sign on slopes descending to the right,
   and Morgenstern--Price did so in its force balance as well.

2. Ponded water.  The water pressure p = gamma_w (y_w - y) is hydrostatic on
   the whole boundary of the sliding mass (ground surface: ponded load; slip
   surface: pore pressure), so the total-stress analysis must equal a dry
   analysis with buoyant unit weight below the water level.  The reference
   ground carries no water at all, so it shares none of the water code.
   Bishop and Janbu (no interslice shear) satisfy this to discretisation
   accuracy.  Spencer and GLE assume X = lambda f(x) E, and E is the total
   interslice force in one analysis and the effective one in the other, so
   the two differ slightly by construction (0.2 %); a looser bound applies.
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, Material, Region
from slidevibes.lem import (PointLoad, bishop, build_slices, fellenius, janbu_corrected,
                            morgenstern_price, ponded_loads)

G, GW, C, PHI = 20.0, 9.81, 10.0, 30.0
SURF = [(0.0, 10.0), (20.0, 10.0), (40.0, 0.0), (80.0, 0.0)]
CIRCLE = Circle(30.0, 25.0, 27.0)


def _mirror(pts):
    return [(80.0 - x, y) for x, y in pts][::-1]


def _ground(mirror=False, phreatic=None, c=C):
    s = _mirror(SURF) if mirror else SURF
    poly = s + [(80.0, -15.0), (0.0, -15.0)]
    return Ground(np.array(s), [Region(Material("s", G, c, PHI), np.array(poly))],
                  base_y=-15.0, phreatic=phreatic, gamma_w=GW)


def _all(sl, circle, **kw):
    return np.array([bishop(sl, circle=circle, **kw), fellenius(sl, circle=circle, **kw),
                     morgenstern_price(sl, "constant", circle=circle, **kw),
                     morgenstern_price(sl, "half_sine", circle=circle, **kw),
                     janbu_corrected(sl, circle, **kw)[0]])


@pytest.mark.parametrize("case", ["seismic", "point_load", "ponded"])
def test_mirror_image_gives_the_same_factor_of_safety(case):
    vals = []
    for mirror in (False, True):
        wt = np.array([(0.0, 5.0), (80.0, 5.0)]) if case == "ponded" else None
        g = _ground(mirror, phreatic=wt)
        c = Circle(80.0 - CIRCLE.xc, CIRCLE.yc, CIRCLE.R) if mirror else CIRCLE
        sl = build_slices(g, c, n_slices=200)
        kw = {}
        if case == "seismic":
            kw["kh"] = 0.15
        elif case == "point_load":       # 50 kN/m toward the toe, at the crest
            kw["loads"] = [PointLoad(fx=-50.0 if mirror else 50.0, fy=0.0,
                                     x=65.0 if mirror else 15.0, y=10.0)]
        else:
            kw["loads"] = ponded_loads(g, sl)
        vals.append(_all(sl, c, **kw))
    assert np.all(np.isfinite(vals))
    # Bishop, Fellenius, Spencer, Janbu exactly; GLE's half-sine is sampled on
    # slightly different slice positions in the mirror, hence 1e-3
    np.testing.assert_allclose(vals[0][[0, 1, 2, 4]], vals[1][[0, 1, 2, 4]], rtol=1e-6)
    np.testing.assert_allclose(vals[0][3], vals[1][3], rtol=1e-3)


def test_seismic_lowers_the_factor_of_safety_on_a_right_facing_slope():
    g = _ground()
    sl = build_slices(g, CIRCLE, n_slices=200)
    assert np.all(_all(sl, CIRCLE, kh=0.15) < _all(sl, CIRCLE))


def _buoyant_reference(yw, c=C):
    """Dry ground, buoyant unit weight below y = yw, total above."""
    if yw >= 10.0:
        poly = SURF + [(80.0, -15.0), (0.0, -15.0)]
        regs = [Region(Material("s", G - GW, c, PHI), np.array(poly))]
    else:                      # yw = 5: water level meets the face at x = 30
        below = [(0.0, -15.0), (80.0, -15.0), (80.0, 0.0), (40.0, 0.0), (30.0, 5.0), (0.0, 5.0)]
        above = [(0.0, 5.0), (30.0, 5.0), (20.0, 10.0), (0.0, 10.0)]
        regs = [Region(Material("s", G - GW, c, PHI), np.array(below)),
                Region(Material("s", G, c, PHI), np.array(above))]
    return Ground(np.array(SURF), regs, base_y=-15.0)


@pytest.mark.parametrize("yw", [15.0, 5.0])     # fully submerged; reservoir at the toe
def test_ponded_water_equals_buoyant_unit_weight(yw):
    # cohesionless (1 Dec 2026): with cohesion, thin crest slices of the dry
    # buoyant reference have N' < 0 with no pore pressure, so they lose their
    # friction (lem.NO_TENSION_FRICTION, a rule on the TOTAL normal force),
    # while in the wet model N' + u l stays compressive -- the identity then
    # holds only approximately (4.5e-4 on Bishop)
    wet = _ground(phreatic=np.array([(0.0, yw), (80.0, yw)]), c=0.0)
    dry = _buoyant_reference(yw, c=0.0)
    sw = build_slices(wet, CIRCLE, n_slices=400)
    sd = build_slices(dry, CIRCLE, n_slices=400)
    loads = ponded_loads(wet, sw)
    assert loads, "the water above the ground must produce surface loads"
    a = _all(sw, CIRCLE, loads=loads)
    b = _all(sd, CIRCLE)
    np.testing.assert_allclose(a[0], b[0], rtol=1e-4)    # Bishop
    np.testing.assert_allclose(a[4], b[4], rtol=1e-4)    # Janbu corrected
    np.testing.assert_allclose(a[2:4], b[2:4], rtol=5e-3)  # Spencer, GLE
    # and leaving the water load out is not a small error
    assert not np.isclose(bishop(sw, circle=CIRCLE), b[0], rtol=0.02)
