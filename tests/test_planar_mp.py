"""Spencer and GLE on a single planar slip surface (15 Dec 2026).

With all slice bases parallel, horizontal force equilibrium of the whole
mass does not involve the interslice forces, so it fixes F independently of
lambda; the usual solve (lambda for each trial F) found no root
(GeoStudio's 'Limit Equilibrium Formulation', analysis 2: SLOPE/W 2.6127,
brink no_root_in_range).  brink.lem._mp_parallel_bases solves F from force
equilibrium and lambda from moment equilibrium instead.  The model here is
the project's own (no third-party file)."""
from __future__ import annotations

import numpy as np
import pytest

import brink.api as api
from brink import lem


def _model(methods, water=True):
    m = {
        "brink": "0.4", "units": "SI",
        "geometry": {"ground_surface": [[0, 20], [15, 20], [35, 10], [45, 10]], "base_y": 0},
        "materials": {"soil": {"unit_weight": 19, "cohesion": 8, "friction_angle": 27}},
        "regions": [{"material": "soil",
                     "polygon": [[0, 20], [15, 20], [35, 10], [45, 10], [45, 0], [0, 0]]}],
        "analysis": {"methods": methods, "slices": 30,
                     "surface": {"type": "polyline", "points": [[9.0, 20.0], [35.0, 10.0]]}},
    }
    if water:
        m["water"] = {"water_table": [[0, 14], [20, 13], [35, 10], [45, 10]]}
    return m


@pytest.mark.parametrize("water", [False, True])
def test_spencer_and_gle_equal_force_equilibrium_on_a_plane(water):
    r = api.run(_model(["janbu_corrected", "spencer", "gle"], water))["results"]
    assert r["spencer"]["converged"] and r["gle"]["converged"]
    # a plane has no depth: Janbu's correction factor is 1, and its F is the
    # force-equilibrium F at lambda = 0, which on a plane holds for every lambda
    F = r["janbu_corrected"]["factor_of_safety"]
    assert r["spencer"]["factor_of_safety"] == pytest.approx(F, rel=1e-9)
    assert r["gle"]["factor_of_safety"] == pytest.approx(F, rel=1e-9)
    for m in ("spencer", "gle"):
        assert any("all slice bases are parallel" in w for w in r[m]["warnings"])
        eq = r[m]["equilibrium_curves"]
        assert eq is not None and eq["crossings"] == 1


def test_lambda_closes_moment_equilibrium():
    from brink.analysis import _moment_surface
    from brink.geometry import PolylineSurface
    from brink.model import load
    g = load(_model(["spencer"])).ground
    surf = PolylineSurface(np.array([[9.0, 20.0], [35.0, 10.0]]))
    sl = lem.build_slices(g, surf, n_slices=30, interval=lem.surface_ground_interval(g, surf))
    arrays = lem._mp_slice_arrays(sl, circle=_moment_surface(surf, None))
    f = np.ones(sl.n_slices)
    F, lam = lem._mp_parallel_bases(arrays, f, lem._mp_scan_grid(1.0, 4.0, 31))
    W = float(np.sum(np.abs(arrays["W"])))
    assert abs(lem._march_flat(arrays, F, lam, f)[0]) < 1e-9 * W
    for l_ in (-1.0, 0.0, 1.0):                 # force equilibrium for every lambda
        assert abs(lem._E_of(arrays, F, l_, f)) < 1e-9 * W


def test_not_used_when_bases_are_not_parallel():
    arrays = {"sin_a": np.array([0.3, 0.35, 0.4]), "W": np.ones(3)}
    assert lem._mp_parallel_bases(arrays, np.ones(3), np.linspace(1, 2, 5)) is None
