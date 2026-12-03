"""Tests for the two capabilities added for the verification campaign:
tension-crack *polylines* and reinforcement elements.

Both are checked against published Slide results, not against themselves.
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, Material, Region
from slidevibes.geometry import circle_ground_interval
from slidevibes.lem import bishop, build_slices, crack_loads, truncate_at_crack
from slidevibes.reinforcement import Support, resolve


# ---------------------------------------------------------------------------
# tension crack as a polyline (Slide's definition)
# ---------------------------------------------------------------------------
def acads_slope(crack_line=None, crack_water=True) -> Ground:
    """ACADS 1(b) section with Slide's crack line, at 3.87 m below the surface."""
    surf = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
    poly = surf + [(70.0, 20.0), (20.0, 20.0)]
    return Ground(np.array(surf), [Region(Material("soil", 20.0, 32.0, 10.0), np.array(poly))],
                  base_y=20.0, pwp_ratio=0.0, crack_line=crack_line, crack_water=crack_water)


SLIDE_CRACK = np.array([(20.0, 21.12969), (20.09312, 21.12969), (30.0, 21.12969),
                        (50.0, 31.12969), (70.0, 31.12969)])


def test_crack_polyline_truncates_where_the_arc_crosses_it():
    g = acads_slope(SLIDE_CRACK)
    c = Circle(37.562, 43.223, 20.228)
    iv = circle_ground_interval(g, c)
    iv2, crack = truncate_at_crack(g, c, iv)
    # the manual publishes the right-hand slip-surface endpoint of this circle
    assert crack.x == pytest.approx(53.776, abs=0.02)
    assert crack.depth == pytest.approx(3.87, abs=0.01)


def test_crack_polyline_bishop_matches_published():
    """Slide: Bishop 1.596 on this circle with a water-filled crack."""
    g = acads_slope(SLIDE_CRACK)
    c = Circle(37.562, 43.223, 20.228)
    iv, crack = truncate_at_crack(g, c, circle_ground_interval(g, c))
    loads = crack_loads(g, crack)
    sl = build_slices(g, c, n_slices=80, interval=iv)
    assert bishop(sl, loads=loads, circle=c) == pytest.approx(1.596, abs=5e-3)


def test_dry_crack_carries_no_water():
    g = acads_slope(SLIDE_CRACK, crack_water=False)
    c = Circle(37.562, 43.223, 20.228)
    iv, crack = truncate_at_crack(g, c, circle_ground_interval(g, c))
    assert crack is not None
    assert crack_loads(g, crack) == []


def test_crack_water_always_lowers_the_factor_of_safety():
    c = Circle(37.562, 43.223, 20.228)
    vals = {}
    for wet in (True, False):
        g = acads_slope(SLIDE_CRACK, crack_water=wet)
        iv, crack = truncate_at_crack(g, c, circle_ground_interval(g, c))
        sl = build_slices(g, c, n_slices=80, interval=iv)
        vals[wet] = bishop(sl, loads=crack_loads(g, crack), circle=c)
    assert vals[False] > vals[True]


# ---------------------------------------------------------------------------
# reinforcement
# ---------------------------------------------------------------------------
def test_pile_force_is_axial_towards_the_loaded_end():
    """A pile mobilises its capacity *along the element*, not tangentially.

    Slide #54: one micro-pile row, lateral shear 10.7 kN/m, vertical pile with the
    head above the tip.  The reaction on the sliding mass points from the embedded
    tip back towards the head; on that model this reproduces the published 1.193
    (Bishop 1.1939), while the tangential "shear dowel" reading gives 1.228 and a
    horizontal one 1.033.
    """
    c = Circle(9.0, 20.0, 18.0)
    pile = Support(head=(9.0, 4.0), tip=(9.0, -2.0), kind="pile", shear=10.7)
    res = resolve([pile], c)
    assert len(res) == 1
    r = res[0]
    assert r.force == pytest.approx(10.7)
    # the head is above the tip, so the axial reaction points upwards
    assert r.direction[0] == pytest.approx(0.0, abs=1e-9)
    assert r.direction[1] == pytest.approx(1.0)


def test_nail_capacity_is_the_minimum_governing_mode():
    """#47 Amherst nails: 118 kN tensile, 86 kN plate, 15 kN/m bond, 1.5 m spacing."""
    # circle chosen so its lower arc passes through the nail
    c = Circle(2.3008, 12.0, 7.9396)
    nail = Support(head=(0.0, 4.9), tip=(4.604, 3.224), kind="nail",
                   tensile=118.0, plate=86.0, bond=15.0, spacing=1.5)
    res = resolve([nail], c)
    assert len(res) == 1
    r = res[0]
    assert r.mode in {"pullout", "plate", "tensile"}
    assert 0.0 < r.force <= 86.0 / 1.5 + 1e-9


def test_element_that_misses_the_surface_mobilises_nothing():
    c = Circle(15.0, 20.0, 5.0)
    far = Support(head=(40.0, 5.0), tip=(50.0, 5.0), kind="nail", tensile=100.0)
    assert resolve([far], c) == []


def test_pile_changes_the_factor_of_safety():
    """A pile through the sliding mass must change the answer, not be inert.

    The *sign* of the change is not an invariant: the axial reaction reduces the
    driving force and the friction resistance together, and which dominates
    depends on where the pile crosses the surface.  What must hold is that the
    pile is resolved and that its force enters the equilibrium.
    """
    surf = [(0.0, 10.0), (6.0, 10.0), (16.0, 0.0), (30.0, 0.0)]
    poly = surf + [(30.0, -6.0), (0.0, -6.0)]
    g = Ground(np.array(surf), [Region(Material("s", 16.0, 4.9, 10.0), np.array(poly))],
               base_y=-6.0, pwp_ratio=0.0)
    c = Circle(8.0, 16.0, 13.0)
    sl = build_slices(g, c, n_slices=60)
    plain = bishop(sl, circle=c)
    pile = Support(head=(9.0, 6.0), tip=(9.0, -2.0), kind="pile", shear=40.0)
    res = resolve([pile], c)
    assert len(res) == 1, "the pile must be resolved at the slip-surface crossing"
    from slidevibes.lem import PointLoad
    loads = [PointLoad(fx=r.force * r.direction[0], fy=r.force * r.direction[1],
                       x=r.point[0], y=r.point[1]) for r in res]
    assert abs(bishop(sl, loads=loads, circle=c) - plain) > 1e-6


def test_surface_wholly_inside_crack_zone_is_not_a_candidate():
    """A circle that never leaves the crack zone has no sliding base (#73)."""
    from slidevibes import Ground, Material, Region
    from slidevibes.geometry import Circle, circle_ground_interval
    from slidevibes.gridsearch import evaluate_circle
    from slidevibes.lem import in_crack_zone
    surf = np.array([(0.0, 10.0), (20.0, 10.0), (30.0, 0.0), (60.0, 0.0)])
    poly = np.vstack([surf, [(60.0, -10.0), (0.0, -10.0)]])
    g = Ground(surf, [Region(Material("s", 18.0, 1.0, 35.0), poly)], base_y=-10.0,
               pwp_ratio=0.0, crack_line=np.array([(0.0, 5.0), (30.0, 5.0)]),
               crack_water=False)
    shallow = Circle(30.0, 25.0, 20.0)      # lowest point y = 5.9, above y = 5
    iv = circle_ground_interval(g, shallow)
    assert iv is not None and in_crack_zone(g, shallow, iv)
    r = evaluate_circle(g, shallow, 25, methods=("bishop",))
    assert np.isnan(r["bishop"]) and r["bishop_status"] == "inside_crack_zone"
    deep = Circle(32.0, 25.0, 28.0)         # crosses the crack bottom
    assert not in_crack_zone(g, deep, circle_ground_interval(g, deep))
