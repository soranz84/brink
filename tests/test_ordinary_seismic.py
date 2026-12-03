"""Ordinary method under a pseudo-static seismic load: every force on a slice
is resolved normal to its base, so on a dry slice N = W cos(a) - kh W sin(a)
(sin(a) signed positive where the base dips in the sliding direction).

Before 2 Dec 2026 kh entered only the driving moment; Slide's #051
(Table 51.2, kh = 0.1) gives Ordinary 1.145, this form 1.1447, the former
1.1801 (see slidevibes.lem._seismic_normal).
"""
from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, Material, Region
from slidevibes.lem import build_slices, fellenius_solve

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
CIRCLE = Circle(29.104, 55.527, 30.527)


@pytest.fixture(scope="module")
def slices():
    poly = SURFACE + [(70.0, 20.0), (20.0, 20.0)]
    ground = Ground(np.array(SURFACE), [Region(Material("soil", 20.0, 3.0, 19.6), np.array(poly))],
                    base_y=20.0, pwp_ratio=0.0)
    return build_slices(ground, CIRCLE, n_slices=80)


def test_seismic_force_resolved_normal_to_base(slices):
    kh = 0.1
    s = fellenius_solve(slices, circle=CIRCLE, kh=kh)
    w = slices.weight
    expected = w * slices.cos_a - kh * w * slices.sin_a
    np.testing.assert_allclose(s.normals, expected, rtol=0, atol=1e-9)


def test_seismic_factor_from_resolved_normals(slices):
    # F = sum(c l + N tan phi) / (driving moment / R), driving including kh W
    kh = 0.1
    s = fellenius_solve(slices, circle=CIRCLE, kh=kh)
    resisting = np.sum(np.maximum(slices.c_force + s.normals * slices.tan_phi, 0.0))
    w = slices.weight
    arm = slices.slide_sign * (CIRCLE.yc - slices.y_centroid)
    driving = np.sum(w * slices.drive_sin) + np.sum(kh * w * slices.slide_sign * arm) / CIRCLE.R
    assert s.F == pytest.approx(resisting / driving, rel=1e-12)
    assert s.F < fellenius_solve(slices, circle=CIRCLE).F
