"""A solver must never return a number that is not a converged, admissible
factor of safety.

These tests cover the failure modes behind the implausible values the
verification ledger used to print as results (``inf``, ``0``, ``-932``,
``-2.8e18``):

* a trial mass with no driving moment or force: F is undefined, so ``nan``,
  not ``inf``;
* an iteration that does not converge within ``max_iter``: ``nan``, never the
  last iterate;
* a non-positive F, for example under pore pressure large enough to make the
  base normal tensile: ``nan``;
* the grid search must never select a ``nan`` or non-positive value as the
  minimum;
* the report layer must print *rejected*, never the number.

They use the ACADS 1(a) geometry and published critical circle (VP1), so the
admissible baseline is the verified Bishop value 0.987.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from brink import Circle, Ground, Material, Region
from brink.gridsearch import CircleResult, GridSearchResult
from brink.lem import bishop, build_slices, fellenius, janbu_simplified

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
CIRCLE = Circle(29.104, 55.527, 30.527)


@pytest.fixture(scope="module")
def slices():
    poly = SURFACE + [(SURFACE[-1][0], BASE_Y), (SURFACE[0][0], BASE_Y)]
    mat = Material("soil", 20.0, 3.0, 19.6)
    ground = Ground(np.array(SURFACE), [Region(mat, np.array(poly))],
                    base_y=BASE_Y, pwp_ratio=0.0)
    sl = build_slices(ground, CIRCLE, n_slices=80)
    assert sl is not None
    return sl


def test_baseline_is_admissible(slices):
    # guards the other tests: the unmodified case still gives the verified value
    assert bishop(slices) == pytest.approx(0.987, abs=5e-3)
    assert np.isfinite(janbu_simplified(slices))


@pytest.mark.parametrize("solver", [fellenius, bishop, janbu_simplified])
def test_no_driving_mass_is_nan_not_inf(slices, solver):
    # reversing every base inclination makes the mass resist instead of drive
    flipped = replace(slices, sin_a=-slices.sin_a, arm=-slices.arm)
    f = solver(flipped)
    assert np.isnan(f), f"{solver.__name__} returned {f} for a non-driving mass"


@pytest.mark.parametrize("solver", [bishop, janbu_simplified])
def test_non_convergence_is_nan_not_last_iterate(slices, solver):
    f = solver(slices, max_iter=1)
    assert np.isnan(f), f"{solver.__name__} returned {f} after one iteration"


@pytest.mark.parametrize("solver", [fellenius, bishop, janbu_simplified])
def test_tensile_base_normal_gives_nan_not_negative(slices, solver):
    # pore pressure far beyond the overburden makes every effective normal
    # tensile; with almost no cohesion the resisting sum is negative
    wet = replace(slices, pore=np.full_like(slices.pore, 5000.0),
                  cohesion=np.full_like(slices.cohesion, 1e-3))
    f = solver(wet)
    assert np.isnan(f) or f > 0, f"{solver.__name__} returned {f}"
    assert np.isnan(f), f"{solver.__name__} returned {f} for a tensile base"


def test_grid_best_ignores_nan_and_non_positive():
    def rec(fb):
        return CircleResult(center=(0.0, 0.0), radius=1.0, n_slices=10,
                            bishop=fb, fellenius=fb, spencer=fb, gle=fb)

    from brink.gridsearch import GridSpec
    res = GridSearchResult(spec=GridSpec(0, 1, 0, 1, 1, 1, 1, 10))
    res.records = [rec(-2.77e18), rec(float("nan")), rec(0.0), rec(-7.7),
                   rec(float("inf")), rec(1.25), rec(1.40)]
    best = res.best("bishop")
    assert best is not None and best[1] == pytest.approx(1.25)
    assert not rec(-1.0).valid and not rec(float("nan")).valid and rec(1.0).valid


@pytest.mark.parametrize("solver", [bishop, janbu_simplified])
def test_collapse_onto_trivial_root_is_nan(slices, solver):
    # a cohesionless mass with negligible friction: the iteration converges to
    # F ~ 0, which is the trivial fixed point, not a factor of safety
    from brink.lem import F_TRIVIAL
    dry = replace(slices, cohesion=np.zeros_like(slices.cohesion),
                  tan_phi=np.full_like(slices.tan_phi, 1e-12))
    f = solver(dry)
    assert np.isnan(f), f"{solver.__name__} returned {f} (threshold {F_TRIVIAL})"


def test_report_never_prints_an_inadmissible_value():
    from verification.make_reports import fmt_fs, verdict

    for bad in (float("nan"), float("inf"), -2.77e18, -932.0, 0.0, -1e-9):
        assert "rejected" in fmt_fs(bad)
        assert verdict(bad, 1.0)[0] == "invalid"
    assert fmt_fs(1.2345) == "1.2345"
    assert fmt_fs(None) == "--"


def test_report_shows_admissible_values_of_any_magnitude():
    """No magnitude window: a correct large FS and a wrong small one are both shown.

    #35 surface H is published at 11.23 and reproduced; #29 gives 0.089 against
    a published 1.168, which must be *flagged*, not hidden as "rejected".
    """
    from verification.make_reports import fmt_fs, verdict

    assert fmt_fs(11.2307) == "11.2307"
    assert verdict(11.2307, 11.23)[0] == "pass"
    assert fmt_fs(0.0886) == "0.0886"
    assert verdict(0.0886, 1.168)[0] == "flag"


# ---------------------------------------------------------------------------
# Structured solver status: every failure says *why*
# ---------------------------------------------------------------------------
from brink.lem import (STATUS_MESSAGES, SolveStatus, bishop_solve,  # noqa: E402
                            fellenius_solve, janbu_corrected_solve,
                            janbu_simplified_solve, morgenstern_price_solve)


def test_every_status_has_a_plain_language_message():
    assert set(STATUS_MESSAGES) == set(SolveStatus)
    assert all(len(m) > 20 for m in STATUS_MESSAGES.values())


def test_converged_solution_carries_value_and_status(slices):
    s = bishop_solve(slices)
    assert s.ok and s.status is SolveStatus.CONVERGED
    assert s.F == pytest.approx(bishop(slices), abs=0.0)   # wrapper is identical
    assert 1 <= s.iterations < 500


@pytest.mark.parametrize("solve", [fellenius_solve, bishop_solve, janbu_simplified_solve])
def test_status_no_driving_mass(slices, solve):
    s = solve(replace(slices, sin_a=-slices.sin_a, arm=-slices.arm))
    assert s.status is SolveStatus.NO_DRIVING_MASS and np.isnan(s.F) and not s.ok


@pytest.mark.parametrize("solve", [bishop_solve, janbu_simplified_solve])
def test_status_not_converged(slices, solve):
    s = solve(slices, max_iter=1)
    assert s.status is SolveStatus.NOT_CONVERGED and np.isnan(s.F)


@pytest.mark.parametrize("solve", [fellenius_solve, bishop_solve, janbu_simplified_solve])
def test_status_non_positive(slices, solve):
    wet = replace(slices, pore=np.full_like(slices.pore, 5000.0),
                  cohesion=np.full_like(slices.cohesion, 1e-3))
    s = solve(wet)
    assert s.status is SolveStatus.NON_POSITIVE and np.isnan(s.F)


@pytest.mark.parametrize("solve", [bishop_solve, janbu_simplified_solve])
def test_status_trivial_root(slices, solve):
    dry = replace(slices, cohesion=np.zeros_like(slices.cohesion),
                  tan_phi=np.full_like(slices.tan_phi, 1e-12))
    s = solve(dry)
    assert s.status is SolveStatus.TRIVIAL_ROOT and np.isnan(s.F)


def test_janbu_corrected_propagates_the_simplified_status(slices):
    s = janbu_corrected_solve(replace(slices, sin_a=-slices.sin_a, arm=-slices.arm), CIRCLE)
    assert s.status is SolveStatus.NO_DRIVING_MASS
    ok = janbu_corrected_solve(slices, CIRCLE)
    assert ok.ok and ok.F == pytest.approx(0.990, abs=5e-3)   # VP1 published


def test_morgenstern_price_statuses_and_tension_warning(slices):
    """GLE on VP1's published circle converges to 0.986 with a recorded warning.

    The last (crest) slice carries N' = -0.03 kN/m out of a 948 kN/m mass.  That
    is reported as a warning, not a rejection: rejecting it would reject the
    published solution.  (Until 27 Nov 2026 the base-normal check unpacked the
    closing interslice force instead of N' and never ran.)
    """
    fb = bishop(slices)
    sp = morgenstern_price_solve(slices, "constant", f_seed=fb)
    gle = morgenstern_price_solve(slices, "half_sine", f_seed=fb)
    assert sp.ok and sp.F == pytest.approx(0.986, abs=5e-3) and not sp.warnings
    assert gle.ok and gle.F == pytest.approx(0.986, abs=5e-3)
    # the tension warning, and (since 3 Dec 2026) the interslice strength
    # diagnostic (ratio 0.93; tests/test_interslice_strength.py)
    assert len(gle.warnings) == 2 and "tensile effective base normal" in gle.warnings[0]
    assert gle.warnings[1].startswith("interslice shear exceeds")
    # a mass that does not drive has no equilibrium in the bracket
    s = morgenstern_price_solve(replace(slices, sin_a=-slices.sin_a, arm=-slices.arm), "constant", f_seed=None)
    assert s.status is SolveStatus.NO_ROOT_IN_RANGE and np.isnan(s.F)
