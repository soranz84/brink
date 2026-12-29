"""Morgenstern--Price solver internals (27 Nov 2026 speed-up).

* The vectorised march used to scan for lambda brackets gives bit-identical
  values to the scalar march.
* A converged Spencer/GLE solution satisfies both moment and horizontal
  force equilibrium (the solver now checks the moment residual; before, a
  bracketing step could close onto a discontinuity of the residual).
"""

from __future__ import annotations

import numpy as np
import pytest

from brink import Circle, Ground, Material, Region
from brink.lem import (_E_of, _E_vec, _march_flat, _mp_slice_arrays, _solve_lambda,
                            bishop, build_slices, morgenstern_price_solve)


def _case():
    surf = np.array([(0.0, 10.0), (20.0, 10.0), (40.0, 0.0), (80.0, 0.0)])
    poly = np.vstack([surf, [(80.0, -15.0), (0.0, -15.0)]])
    g = Ground(surf, [Region(Material("s", 20.0, 10.0, 30.0), poly)], base_y=-15.0,
               phreatic=np.array([(0.0, 6.0), (80.0, -1.0)]), gamma_w=9.81)
    c = Circle(30.0, 25.0, 27.0)
    return g, c, build_slices(g, c, n_slices=40)


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_vectorised_march_is_bit_identical(kind):
    g, c, sl = _case()
    a = _mp_slice_arrays(sl, circle=c, kh=0.1)
    a["radius"] = c.R
    n = a["cos_a"].size
    if kind == "constant":
        f = np.ones(n)
    else:   # half-sine of the normalised x of the slice boundaries (lem.INTERSLICE_X)
        edges = sl.x_left + np.concatenate([[0.0], np.cumsum(sl.b)])
        f = np.sin(np.pi * (edges - edges[0]) / (edges[-1] - edges[0]))[:n]
    lams = np.linspace(-6.0, 6.0, 481)
    for F in (0.6, 1.0, 1.7, 3.0):
        vec = _E_vec(a, F, lams, f)
        for lam, v in zip(lams, vec):
            s = _E_of(a, F, float(lam), f)
            if s is None:
                assert np.isnan(v)
            else:
                assert v == s


@pytest.mark.parametrize("floor", ["circles", False])
@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_converged_solution_satisfies_both_equilibria(kind, floor, monkeypatch):
    """One slice of this case is in tension, so the strength floor applies
    where it is on: the equations are those of the solution."""
    from brink import lem
    monkeypatch.setattr(lem, "MP_STRENGTH_FLOOR", floor)
    g, c, sl = _case()
    sol = morgenstern_price_solve(sl, kind, circle=c, kh=0.1)
    assert sol.status.value == "converged"
    a = _mp_slice_arrays(sl, circle=c, kh=0.1)
    a["radius"] = c.R
    a["floor"] = bool(floor)
    n = a["cos_a"].size
    if kind == "constant":
        f = np.ones(n)
    else:   # half-sine of the normalised x of the slice boundaries (lem.INTERSLICE_X)
        edges = sl.x_left + np.concatenate([[0.0], np.cumsum(sl.b)])
        # the value at each slice's right-hand boundary (30 Nov 2026)
        f = np.sin(np.pi * (edges - edges[0]) / (edges[-1] - edges[0]))[1:]
        f[-1] = 1e-3
    lam = _solve_lambda(a, sol.F, f)
    r, e = _march_flat(a, sol.F, lam, f)
    scale = float(np.sum(np.abs(a["W"])))
    assert abs(e) < 1e-6 * scale and abs(r) < 1e-5 * scale
    # and it is close to Bishop, as Spencer/GLE are on a circle
    assert sol.F == pytest.approx(bishop(sl, circle=c, kh=0.1), rel=0.05)


# --- base-normal denominator check (28 Nov 2026) ---------------------------
from pathlib import Path

from brink.lem import MP_D_MIN, SolveStatus

_MODELS = Path(__file__).resolve().parents[2] / "Slope Stability Verification"


def _slim_circle(tag, xc, yc, r, n=25):
    from brink.slim import read_slim
    from brink.slimmodel import build_ground
    p = _MODELS / f"slope stability {tag}.slim"
    if not p.exists():
        pytest.skip("verification models not available")
    g = build_ground(read_slim(str(p)))
    c = Circle(xc, yc, r)
    return c, build_slices(g, c, n_slices=n)


def test_artefact_root_near_zero_denominator_is_rejected():
    # #082 search circle: Bishop 1.787 and Spencer 1.792 agree, but the GLE
    # root 1.523 sits where a slice denominator D ~ 0.002 (N' ~ -2e7 kN/m).
    c, sl = _slim_circle("#082_-_duncan_page230_figure_14-20a",
                         142.0, 107.2, 94.42342020372604)
    gle = morgenstern_price_solve(sl, "half_sine", circle=c)
    # Since 29 Nov 2026 the half-sine is a function of x (as Slide's interslice
    # data confirm), not of the slice index; with it GLE no longer reaches the
    # artefact root and converges next to Bishop and Spencer.  Either way the
    # artefact 1.523 must never be returned.
    assert (gle.status is SolveStatus.MP_DENOMINATOR or
            (gle.status.value == "converged" and gle.F == pytest.approx(bishop(sl, circle=c), rel=0.01)))
    sp = morgenstern_price_solve(sl, "constant", circle=c)
    assert sp.status.value == "converged"
    assert sp.F == pytest.approx(bishop(sl, circle=c), rel=0.01)


def test_physical_crest_tension_is_kept():
    # #036 critical circle: GLE carries crest tension (N' = -13.7 kN/m, more
    # than the thin crest slice weighs) but D >= 0.8 everywhere: admissible.
    c, sl = _slim_circle("#036", 3.59, 19.715, 14.773284752405988)
    for kind in ("constant", "half_sine"):
        s = morgenstern_price_solve(sl, kind, circle=c)
        assert s.status.value == "converged", kind
    assert MP_D_MIN == 0.2
