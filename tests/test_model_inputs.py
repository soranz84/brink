"""Model-reading details that change results: failure direction and surface ends."""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Ground, Material, Region
from slidevibes.geometry import PolylineSurface
from slidevibes.slimmodel import direction_sign


def test_direction_sign_mapping():
    # "left to right": the mass moves toward +x, i.e. the slope descends to the right
    assert direction_sign("left to right") == 1.0
    assert direction_sign("right to left") == -1.0
    assert direction_sign("") is None
    assert direction_sign(None) is None


def _wall() -> Ground:
    """#48-like: crest y = 8 for x < 12, vertical face at x = 12, toe y = 1."""
    surf = [(0.0, 8.0), (12.0, 8.0), (12.00000002, 1.0), (20.0, 1.0)]
    poly = surf + [(20.0, 0.0), (0.0, 0.0)]
    return Ground(np.array(surf), [Region(Material("s", 20.0, 3.0, 38.0), np.array(poly))],
                  base_y=0.0, pwp_ratio=0.0)


def test_end_on_a_wall_toe_is_not_extended():
    """An end exactly at the toe of a vertical face already daylights.

    It used to be extended through the foundation to the model base, because
    y_top at the face returns the crest elevation (Verification Problem #48).
    """
    g = _wall()
    plane = PolylineSurface(np.array([(9.452, 8.0), (12.0, 1.0)]))
    ext = plane.with_ends_on_ground(g)
    assert ext.points.shape == (2, 2)
    np.testing.assert_allclose(ext.points, plane.points)


def test_end_inside_the_soil_is_still_extended():
    g = _wall()
    plane = PolylineSurface(np.array([(9.0, 6.0), (12.0, 1.0)]))   # starts below the crest
    ext = plane.with_ends_on_ground(g)
    assert ext.points.shape[0] == 3
    assert ext.points[0, 1] == pytest.approx(8.0, abs=1e-6)       # reaches the crest
    np.testing.assert_allclose(ext.points[-1], (12.0, 1.0))       # toe end untouched


def test_ponded_length_detects_water_above_ground():
    """A reservoir over the toe is detected; a water table inside the slope is not."""
    from dataclasses import replace
    from slidevibes.geometry import ponded_length

    surf = [(0.0, 10.0), (10.0, 10.0), (20.0, 0.0), (40.0, 0.0)]
    poly = surf + [(40.0, -10.0), (0.0, -10.0)]
    g = Ground(np.array(surf), [Region(Material("s", 20.0, 10.0, 25.0), np.array(poly))],
               base_y=-10.0, pwp_ratio=0.0)
    inside = replace(g, phreatic=np.array([(0.0, 8.0), (20.0, -1.0), (40.0, -1.0)]))
    assert ponded_length(inside) == 0.0
    pond = replace(g, phreatic=np.array([(0.0, 5.0), (40.0, 5.0)]))
    # water at y = 5 stands on the face from x = 15 and over the toe to x = 40
    assert ponded_length(pond) == pytest.approx(25.0, abs=0.05)


def test_infinite_strength_zone_excludes_crossing_surfaces():
    """A base inside an excluded (bedrock) region is detected; one along its top is not."""
    from slidevibes.geometry import crosses_excluded

    soil = Region(Material("s", 20.0, 10.0, 25.0),
                  np.array([(0.0, 0.0), (40.0, 0.0), (40.0, 10.0), (0.0, 10.0)]))
    rock = Region(Material("rock", 22.0, 0.0, 0.0),
                  np.array([(0.0, -10.0), (40.0, -10.0), (40.0, 0.0), (0.0, 0.0)]),
                  excluded=True)
    g = Ground(np.array([(0.0, 10.0), (40.0, 10.0)]), [soil, rock], base_y=-10.0,
               pwp_ratio=0.0)
    x = np.array([5.0, 10.0, 15.0])
    assert not crosses_excluded(g, x, np.array([5.0, 2.0, 5.0]))
    assert not crosses_excluded(g, x, np.array([5.0, 0.0, 5.0]))    # along the top
    assert crosses_excluded(g, x, np.array([5.0, -1.0, 5.0]))
