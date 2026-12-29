"""Equilibrium curves F(lambda) of a Morgenstern--Price (Spencer, GLE)
solution and a check that their crossing is unambiguous.

For a fixed interslice scaling lambda, moment equilibrium alone gives a
factor of safety Fm(lambda) and horizontal force equilibrium alone gives
Ff(lambda); the Morgenstern--Price solution is where the two curves cross
(Fredlund & Krahn 1977; GeoStudio, "Stability Modeling with GeoStudio",
2025, sec. 2.5, which asks that the cross-over be unambiguous, sec. 3.11).
brink solves the same equations the other way round (lambda for each trial F,
:func:`brink.lem.morgenstern_price_solve`), so the curves are an independent
view of the same solution.

The check (13 Dec 2026, decided by the project owner): on lambda values
``lam0 + k * step`` within ``half_width`` of the solution's lambda, both
curves are followed by continuation from the solution, and the number of
sign changes of Fm - Ff is counted.  A clean solution crosses once (#090-2
GLE: once, at lambda 0.74); a fortuitous one touches or crosses several
times (#085 active, Spencer 1.182 on an optimised zigzag surface: Fm and Ff
within 0.002 of each other from lambda -1.2 to -0.7, crossing twice).  Gaps,
where a curve has no root near its last value, are reported too.  Nothing is
rejected: the result carries a warning and the curves, for a plot.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

#: half width of the lambda window around the solution, and its step
HALF_WIDTH = 0.5
STEP = 0.02
#: relative steps of the outward search for a root bracket around the last
#: root of a curve (up to a factor 2 either way)
_EXPAND = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)

#: Warn when Spencer on a non-circular surface is below this fraction of GLE
#: (29 Dec 2026, decided by the project owner; a warning only, the factor is
#: kept).  Both methods satisfy force and moment equilibrium and differ only
#: in the interslice function, so on one surface they should lie close
#: together; a Spencer value far below GLE is a sign of a false root.
#: MEASURED on Slide's verification files (verification/spencer_gle_check.py):
#: on 98 surfaces where both converge the ratio is 0.39 to 0.52 on five and
#: 0.974 or more on the rest; on nine more GLE's own minimum is used (0.854
#: on one, 0.960 or more on the rest).  The six low ones are 9% to 49% below
#: their published values.  0.9 is brink's own choice inside these gaps, not
#: a published limit.  False roots that Spencer and GLE share are not found.
SPENCER_GLE_MIN = 0.9


def spencer_gle_check(spencer: float, gle_same: float | None,
                      gle_min: float | None = None) -> dict:
    """Spencer against GLE on a non-circular surface.  ``gle_same``: GLE on
    the same surface; ``gle_min``: GLE's own minimum of the search, used only
    when GLE has no solution on that surface.  Returns the comparison made
    (``compared_with`` None: none was possible) and the warning or None."""
    ok = lambda v: v is not None and np.isfinite(v) and v > 0  # noqa: E731
    ref, what = ((gle_same, "same_surface") if ok(gle_same) else
                 (gle_min, "gle_minimum") if ok(gle_min) else (None, None))
    out = {"compared_with": what, "gle_factor_of_safety": None if ref is None else float(ref),
           "ratio": None, "limit": SPENCER_GLE_MIN, "warning": None}
    if ref is None or not ok(spencer):
        return out
    out["ratio"] = float(spencer / ref)
    if out["ratio"] < SPENCER_GLE_MIN:
        where = ("on the same surface" if what == "same_surface" else
                 "on GLE's own critical surface (GLE has no solution on this one)")
        out["warning"] = (
            f"Spencer ({spencer:.4g}) is {100 * (1 - out['ratio']):.0f}% below GLE ({ref:.4g}) "
            f"{where}; the two methods should lie close together, so this Spencer value is "
            "probably a false solution of the equations. Do not use it as the governing factor "
            "of safety: compare with GLE and Janbu")
    return out


#: The same for GLE below Spencer (29 Dec 2026, decided by the project owner).
#: MEASURED (same script): the ratio is 0.30, 0.58, 0.84 and 0.87 on four
#: models and 0.935 or more on the rest.  The first three are 32% to 44% below
#: their published values, the fourth (#085 passive) only 3.1%: the gap is
#: narrower than for Spencer, so above GLE_SPENCER_LIKELY the warning says
#: "may be", not "is probably", a false solution.  Both limits are brink's own.
GLE_SPENCER_MIN = 0.9
GLE_SPENCER_LIKELY = 0.8


def gle_spencer_check(gle: float, spencer_same: float | None,
                      spencer_min: float | None = None) -> dict:
    """GLE against Spencer on a non-circular surface: the counterpart of
    :func:`spencer_gle_check`, with the two methods exchanged."""
    ok = lambda v: v is not None and np.isfinite(v) and v > 0  # noqa: E731
    ref, what = ((spencer_same, "same_surface") if ok(spencer_same) else
                 (spencer_min, "spencer_minimum") if ok(spencer_min) else (None, None))
    out = {"compared_with": what, "spencer_factor_of_safety": None if ref is None else float(ref),
           "ratio": None, "limit": GLE_SPENCER_MIN, "warning": None}
    if ref is None or not ok(gle):
        return out
    out["ratio"] = float(gle / ref)
    if out["ratio"] < GLE_SPENCER_MIN:
        where = ("on the same surface" if what == "same_surface" else
                 "on Spencer's own critical surface (Spencer has no solution on this one)")
        verdict = ("is probably a false solution of the equations. Do not use it as the governing "
                   "factor of safety: compare" if out["ratio"] < GLE_SPENCER_LIKELY else
                   "may be a false solution of the equations. Do not rely on it alone: compare")
        out["warning"] = (
            f"GLE ({gle:.4g}) is {100 * (1 - out['ratio']):.0f}% below Spencer ({ref:.4g}) "
            f"{where}; the two methods should lie close together, so this GLE value {verdict} "
            "with Spencer and Janbu")
    return out


@dataclass
class CrossoverCheck:
    """Result of :func:`crossover_check`."""
    F: float
    lam: float
    lams: list = field(default_factory=list)
    Fm: list = field(default_factory=list)      # None where not found
    Ff: list = field(default_factory=list)
    crossings: int = 0
    gaps: int = 0

    @property
    def ambiguous(self) -> bool:
        return self.crossings != 1 or self.gaps > 0

    def message(self) -> str | None:
        """A warning for the result, or None when the crossing is clean."""
        if not self.ambiguous:
            return None
        lo, hi = self.lams[0], self.lams[-1]
        parts = []
        if self.crossings != 1:
            parts.append(f"the moment and force equilibrium curves F(lambda) cross "
                         f"{self.crossings} times for lambda in [{lo:.2f}, {hi:.2f}] "
                         f"(a clear solution crosses once)")
        if self.gaps:
            parts.append(f"a curve has no solution near its neighbours at {self.gaps} of "
                         f"{len(self.lams)} lambda values in that range")
        return ("; ".join(parts) + ". The solution may be fortuitous: inspect the "
                "F-lambda plot and compare with the other methods on this surface")

    def as_dict(self) -> dict:
        return {"F": self.F, "lambda": self.lam, "crossings": self.crossings,
                "gaps": self.gaps, "ambiguous": self.ambiguous,
                "lambdas": self.lams, "F_moment": self.Fm, "F_force": self.Ff}


def _root_near(fun, F_prev: float) -> float | None:
    """The root of ``fun`` in F nearest ``F_prev``, from brackets widened
    outward on both sides; None when there is none within a factor 2."""
    f0 = fun(F_prev)
    if f0 is not None and np.isfinite(f0) and f0 == 0.0:
        return F_prev
    lo_F, lo_v = F_prev, f0
    hi_F, hi_v = F_prev, f0
    for e in _EXPAND:
        for side in (-1, 1):
            F_new = F_prev * (1.0 + side * e) if side > 0 else F_prev / (1.0 + e)
            v = fun(F_new)
            if v is None or not np.isfinite(v):
                continue
            ref_F, ref_v = (lo_F, lo_v) if side < 0 else (hi_F, hi_v)
            if ref_v is not None and np.isfinite(ref_v) and ref_v * v <= 0.0:
                a, b = sorted((ref_F, F_new))
                try:
                    r = brentq(lambda F: _finite(fun(F)), a, b, xtol=1e-12, maxiter=100)
                except (ValueError, RuntimeError):
                    r = None
                if r is not None:
                    rv = fun(r)
                    scale = max(1.0, abs(ref_v), abs(v))
                    if rv is not None and abs(rv) < 1e-6 * scale:     # a root, not a pole
                        return float(r)
            if side < 0:
                lo_F, lo_v = F_new, v
            else:
                hi_F, hi_v = F_new, v
    return None


def _finite(v):
    if v is None or not np.isfinite(v):
        raise ValueError("non-finite residual")
    return v


def crossover_check(solution, half_width: float = HALF_WIDTH,
                    step: float = STEP) -> CrossoverCheck | None:
    """The equilibrium curves around a converged Spencer/GLE ``solution``
    (:class:`brink.lem.Solution` carrying ``mp_state``) and their crossings;
    None when the solution does not carry the state (a failed solve, power-
    curve strength, passive supports on a non-circular surface)."""
    from . import lem
    st = getattr(solution, "mp_state", None)
    if st is None or not solution.ok:
        return None
    arrays, f_slice, lam0 = st
    F0 = float(solution.F)
    n = int(round(half_width / step))
    lams = [lam0 + k * step for k in range(-n, n + 1)]

    def fm_at(lam):
        def fm(F):
            o = lem._march_flat(arrays, float(F), float(lam), f_slice)
            return None if o is None else o[0]
        return fm

    def ff_at(lam):
        return lambda F: lem._E_of(arrays, float(F), float(lam), f_slice)

    Fm = [None] * len(lams)
    Ff = [None] * len(lams)
    Fm[n] = Ff[n] = F0
    for curve, maker in ((Fm, fm_at), (Ff, ff_at)):
        for rng in (range(n + 1, len(lams)), range(n - 1, -1, -1)):
            prev = F0
            for i in rng:
                r = _root_near(maker(lams[i]), prev)
                curve[i] = r
                if r is not None:
                    prev = r
    crossings, gaps = count_crossings(Fm, Ff, n)
    return CrossoverCheck(F=F0, lam=float(lam0), lams=[float(x) for x in lams],
                          Fm=Fm, Ff=Ff, crossings=crossings, gaps=gaps)


def count_crossings(Fm, Ff, i_solution: int) -> tuple[int, int]:
    """(crossings, gaps) of two sampled curves: sign changes of Fm - Ff over
    the samples where both exist, the solution's own sample excluded (the
    difference is zero there, so the solution counts as a crossing when its
    neighbours differ in sign).  Curves that meet at the solution without
    crossing (a touching point) count as two crossings: the solution is then
    as ambiguous as two nearby ones.  Gaps: samples, other than the
    solution's, where a curve is missing."""
    d = [None if (a is None or b is None) else a - b for a, b in zip(Fm, Ff)]
    gaps = sum(1 for i, v in enumerate(d) if v is None and i != i_solution)
    seq = [v for i, v in enumerate(d) if v is not None and i != i_solution]
    crossings = sum(1 for a, b in zip(seq, seq[1:]) if a * b < 0.0)
    if crossings == 0 and seq:
        crossings = 2
    return crossings, gaps
