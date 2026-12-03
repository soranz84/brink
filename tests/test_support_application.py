"""Active and passive support application, against the rigid-block closed form.

On a single straight slip plane every slice has the same base inclination and
Janbu's force equilibrium is that of one rigid block.  With the support force
split at the plane into T_N (normal, compressive positive) and T_S (tangential,
positive against sliding), normal equilibrium gives N = W cos(a) + T_N exactly,
and the two force-application types defined in the Slide user's guide
(support tutorial, "Active vs. Passive Support") become::

    passive:  F = [c L + (W cos a + T_N) tan(phi) + T_S] / (W sin a)
    active:   F = [c L + (W cos a + T_N) tan(phi)] / (W sin a - T_S)

Both are independent of the slice machinery, so they check
``reinforcement.apply_supports`` and the solvers' load paths together.

Since 3 Dec 2026 Janbu applies a passive support as Slide's solved #048
shows (lem.JANBU_PASSIVE_HORIZONTAL; observed, not documented): the full
force in the slices' vertical balance and only its horizontal component on
the resisting side.  The passive reference below is the rigid-block solution
of that rule; the documented passive formula above is no longer Janbu's.
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes.lem import build_slices, janbu_simplified, surface_ground_interval
from slidevibes.reinforcement import ResolvedSupport, apply_supports
from tests.test_noncircular import C_, PHI_, planar_wedge


def _case(active: bool, force: float = 120.0, incl_deg: float = 10.0):
    # cohesionless (1 Dec 2026): with cohesion the thin crest slices are in
    # tension and have no frictional strength (lem.NO_TENSION_FRICTION), which
    # the rigid-block closed form does not represent
    g, plane, _ = planar_wedge(c=0.0)
    iv = surface_ground_interval(g, plane)
    sl = build_slices(g, plane, n_slices=40, interval=iv)
    # a nail crossing the plane at its midpoint, pulling into the slope
    # (towards -x, since this slope slides towards +x), inclined below horizontal
    p = (5.0, 7.5)
    th = np.radians(180.0 + incl_deg)
    d = (float(np.cos(th)), float(np.sin(th)))
    r = ResolvedSupport(name="n", kind="nail", point=p, direction=d, force=force,
                        mode="tensile", active=active)
    sl2, loads = apply_supports(sl, [r], plane, g.slide_sign)
    F = janbu_simplified(sl2, loads=loads or None)

    # closed form
    alpha = np.arctan2(15.0, 30.0)
    t_slide = np.array([np.cos(alpha), -np.sin(alpha)])   # down-slope, +x
    n_in = np.array([np.sin(alpha), np.cos(alpha)])       # base normal, into the mass
    fv = force * np.array(d)
    T_S = -float(fv @ t_slide)
    T_N = -float(fv @ n_in)          # compressive on the base when pushing down-in
    W = float(np.sum(sl.weight))
    L = float(np.hypot(30.0, 15.0))
    tp = np.tan(np.radians(PHI_))
    if active:
        F_ref = ((W * np.cos(alpha) + T_N) * tp) / (W * np.sin(alpha) - T_S)
    else:
        # Janbu, passive (lem.JANBU_PASSIVE_HORIZONTAL, observed in Slide's
        # #048, 3 Dec 2026): the full support force in the vertical balance
        #   N cos a + (N tan(phi) / F) sin a = W + V
        # and its horizontal component H on the resisting side of
        #   F N sin a = N tan(phi) cos a + H
        # (V downward and H against sliding, both positive here)
        from scipy.optimize import brentq
        H, V = -float(fv[0]), -float(fv[1])

        def g_(F_):
            N_ = (W + V) / (np.cos(alpha) + tp * np.sin(alpha) / F_)
            return F_ * N_ * np.sin(alpha) - N_ * tp * np.cos(alpha) - H
        F_ref = brentq(g_, 0.05, 20.0, xtol=1e-14)
    return F, F_ref, T_S, T_N


@pytest.mark.parametrize("active", [False, True])
# force directions with no upward component: an upward point load can put its
# slice's base into tension, which then has no frictional strength
# (lem.NO_TENSION_FRICTION, 1 Dec 2026) -- not represented by the block form
@pytest.mark.parametrize("incl", [0.0, 10.0, 20.0, 30.0])
def test_support_matches_block_closed_form(active, incl):
    F, F_ref, T_S, _ = _case(active, incl_deg=incl)
    assert T_S > 0.0                      # the support resists sliding
    assert F == pytest.approx(F_ref, rel=1e-9)


def test_passive_is_lower_than_active_when_F_above_one():
    """The user's guide: passive gives the lower F (when F > 1)."""
    Fp, *_ = _case(False)
    Fa, *_ = _case(True)
    assert Fp > 1.0 and Fa > 1.0
    assert Fp < Fa


def test_passive_does_not_change_janbu_soil_factor():
    """The passive shear is kept out of SliceSet.cohesion (Janbu's b1 uses it)."""
    g, plane, _ = planar_wedge()
    sl = build_slices(g, plane, n_slices=20,
                      interval=surface_ground_interval(g, plane))
    r = ResolvedSupport("n", "nail", (5.0, 7.5), (-1.0, 0.0), 50.0, "tensile")
    sl2, _ = apply_supports(sl, [r], plane, g.slide_sign)
    assert np.array_equal(sl2.cohesion, sl.cohesion)
    assert sl2.shear_extra is not None and sl2.shear_extra.sum() > 0.0
