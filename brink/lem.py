"""Slice discretisation and limit-equilibrium solvers.
Implemented methods
-------------------
* ``fellenius``          - Ordinary Method of Slices (Fellenius, 1936).
* ``bishop``             - Bishop's simplified method (Bishop, 1955).
* ``morgenstern_price``  - Morgenstern--Price method (Morgenstern & Price,
  1965), with selectable interslice-force function ``lambda * f(x)``:
    - ``"constant"``   -> Spencer's method (Spencer, 1967)
    - ``"half_sine"``  -> the "general limit equilibrium" (GLE) variant, i.e.
      the half-sine interslice function available in Slide.
All methods return the factor of safety ``F`` as a float; ``nan`` signals that
no admissible, converged solution was found on that trial surface.  That
includes: a mass with no driving moment/force (the surface does not describe a
failing mass), an iteration that did not converge within ``max_iter``, and a
non-positive ``F`` (not a factor of safety).  A solver never returns the last
iterate of a failed iteration as if it were a result.  Each method also has a
``*_solve`` form returning a :class:`Solution` (``F`` plus a
:class:`SolveStatus` saying *why* it failed); the float functions are thin
wrappers returning ``Solution.F``.  Solver tolerances are
much tighter than the 1e-4 tolerance quoted in the Slide verification manual,
so solver error does not pollute the comparison with published values.
Conventions
-----------
The sliding direction is inferred from the slope geometry
(``Ground.slide_sign``); all formulas assume ``sin(alpha)`` is signed so the
driving term ``sum(W * sin(alpha))`` is positive for the failing mass.
Units: kN, m, kPa.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from . import _kernels
from scipy.optimize import brentq
from .geometry import WEAK_LAYER_TOL, Circle, Ground, PolylineSurface, circle_ground_interval
#: Below this value a "converged" factor of safety is the trivial root F = 0 of
#: the Bishop / Janbu fixed-point iteration, onto which the iteration can
#: collapse for a cohesionless mass; it is reported as not converged (nan).
#: Observed collapsed values in the verification batch are 1e-13 to 1e-12; no
#: engineering factor of safety is anywhere near 1e-6.
F_TRIVIAL = 1e-6


class SolveStatus(str, Enum):
    """Why a solver did or did not return a factor of safety.

    Exactly one status is ``CONVERGED``; every other status means the factor
    of safety is ``nan`` and must not be presented as a result.  The string
    values are stable identifiers (they are written to the result JSON).
    """

    CONVERGED = "converged"
    NO_DRIVING_MASS = "no_driving_mass"
    NOT_CONVERGED = "not_converged"
    NON_POSITIVE = "non_positive_F"
    TRIVIAL_ROOT = "trivial_root"
    M_ALPHA = "m_alpha_nonpositive"
    NO_ROOT_IN_RANGE = "no_root_in_range"
    ADMISSIBILITY_UNCHECKED = "admissibility_unchecked"
    INVALID_GEOMETRY = "invalid_geometry"
    MP_DENOMINATOR = "mp_denominator_below_0.2"
    M_ALPHA_BELOW = "m_alpha_below_0.2"
    MP_INTERSLICE_SHEAR = "interslice_shear_exceeds_strength"
    MP_LAMBDA_RANGE = "lambda_outside_range"
    MP_THRUST_STEEP = "steep_lambda_thrust_outside"
    MP_FALSE_SOLUTION = "interslice_tension_reversed_shear"


#: Plain-language explanation of each status, for reports and the GUI.
STATUS_MESSAGES = {
    SolveStatus.CONVERGED: "converged to an admissible factor of safety",
    SolveStatus.NO_DRIVING_MASS: (
        "the trial surface has no driving moment or force (it does not "
        "describe a failing mass); the factor of safety is undefined"),
    SolveStatus.NOT_CONVERGED: (
        "the iteration did not converge within the iteration limit"),
    SolveStatus.NON_POSITIVE: (
        "the iteration produced a factor of safety <= 0 (typically a tensile "
        "base normal force under high pore pressure)"),
    SolveStatus.TRIVIAL_ROOT: (
        "the iteration collapsed onto the trivial root F = 0 (cohesionless "
        "mass); this is not a solution"),
    SolveStatus.M_ALPHA: (
        "m_alpha = cos(a) + sin(a) tan(phi)/F stayed <= 0 on some slice for "
        "every F tried (steep reversed base inclination)"),
    SolveStatus.NO_ROOT_IN_RANGE: (
        "no factor of safety satisfying both force and moment equilibrium was "
        "found in the searched range"),
    SolveStatus.ADMISSIBILITY_UNCHECKED: (
        "a root was bracketed but the interslice forces could not be "
        "re-evaluated at it, so it is not a confirmed equilibrium"),
    SolveStatus.INVALID_GEOMETRY: (
        "the slip surface geometry is degenerate (zero chord length)"),
    SolveStatus.M_ALPHA_BELOW: (
        "at the converged factor of safety m_alpha = cos(a) + sin(a) tan(phi)/F "
        "is below 0.2 on some slice (Bishop, Janbu); the base normal force "
        "there is unreliable, so the surface is not accepted (Whitman & Bailey "
        "1967; Slide2's 'Check m_alpha < 0.2' option, error code -112)"),
    SolveStatus.MP_DENOMINATOR: (
        "at the root, the base-normal denominator of a slice, m_alpha extended "
        "with the interslice inclination, is below 0.2 (Whitman & Bailey 1967 "
        "criterion; on a circle also not explained by m_alpha itself being "
        "near 0.2); the base normal force there is unreliable, typically a "
        "huge tension, so the root is not accepted as an equilibrium"),
    SolveStatus.MP_INTERSLICE_SHEAR: (
        "at the root, the interslice shear force on some slice boundary exceeds "
        "the shear strength available on that vertical boundary, mobilised at the "
        "same factor of safety ((c h + E' tan phi) / F); the soil cannot transmit "
        "it, so the root is not an admissible equilibrium (Morgenstern & Price "
        "1965; Duncan & Wright)"),
    SolveStatus.MP_LAMBDA_RANGE: (
        "the only root found has an interslice scaling |lambda| above the "
        "admitted range (brink.lem.MP_LAMBDA_MAX, set by the user; no limit "
        "by default): the interslice forces would be inclined more steeply "
        "than the limit admits"),
    SolveStatus.MP_THRUST_STEEP: (
        "on this non-circular surface the root has a steep interslice scaling "
        "(|lambda| above brink.lem.MP_THRUST_LAMBDA_REJECT) and its line of thrust "
        "lies outside the sliding mass on every slice boundary where it is "
        "defined; such roots were far below the published values in the "
        "verification set, so the root is not accepted (off by default)"),
    SolveStatus.MP_FALSE_SOLUTION: (
        "on this non-circular surface the only solution found has strong "
        "tension between the slices together with a reversed interslice shear "
        "(brink.lem.MP_FALSE_SIGNATURE); such solutions were false in every "
        "verification case without supports, so it is not accepted"),
}


@dataclass(frozen=True)
class Solution:
    """A factor of safety together with the solver status that produced it.

    ``F`` is ``nan`` unless ``status`` is ``CONVERGED``.  ``iterations`` is the
    number of fixed-point (Bishop, Janbu) or bisection (Morgenstern--Price)
    steps taken.
    """

    F: float
    status: SolveStatus
    iterations: int = 0
    #: Conditions worth showing next to a converged result (e.g. a tensile
    #: base normal on some slices); they do not invalidate ``F``.
    warnings: tuple[str, ...] = ()
    #: Effective base normal force of each slice at the solution (kN/m), where
    #: the method defines one; used by the non-linear strength iteration.
    normals: np.ndarray | None = None
    #: Morgenstern--Price only: (slice arrays, interslice function at the
    #: slices' right boundaries, lambda) at the solution, for diagnostics
    #: that rebuild the equilibrium curves (brink.convergence; 13 Dec 2026)
    mp_state: tuple | None = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return self.status is SolveStatus.CONVERGED

    @property
    def message(self) -> str:
        return STATUS_MESSAGES[self.status]

    @staticmethod
    def fail(status: SolveStatus, iterations: int = 0) -> "Solution":
        return Solution(float("nan"), status, iterations)


@dataclass
class SliceSet:
    """Per-slice quantities for one trial circle."""
    x_mid: np.ndarray
    b: np.ndarray
    sin_a: np.ndarray
    cos_a: np.ndarray
    y_base: np.ndarray
    y_top: np.ndarray
    weight: np.ndarray  # kN/m
    pore: np.ndarray  # pore pressure at base midpoint, kPa
    cohesion: np.ndarray
    tan_phi: np.ndarray
    x_left: float
    x_right: float
    n_slices: int
    y_centroid: np.ndarray | None = None  # elevation of the slice centroid
    slide_sign: float = 1.0  # +1 slope descends to the right, -1 to the left
    #: Extra base shear *resistance* per slice (kN/m), mobilised with 1/F like
    #: cohesion: the tangential component of a PASSIVE support crossing that
    #: slice's base (see reinforcement.apply_supports).  Kept apart from
    #: ``cohesion`` so the soil's own strength (e.g. Janbu's b1) is unaffected.
    shear_extra: np.ndarray | None = None
    #: Non-linear (power-curve) strength per slice, (n, 4) rows (a, b, c, d),
    #: NaN rows for Mohr-Coulomb slices; None if every slice is linear.  The
    #: solvers then iterate on the base normal stress (``_with_envelope``).
    envelope: np.ndarray | None = None
    #: Moment arm of each slice's weight about the circle centre divided by R,
    #: signed like ``sin_a`` (circles only; None for other surfaces).  See
    #: ``drive_sin``.
    arm: np.ndarray | None = None
    #: passive supports as full force vectors (PointLoads), and the part of
    #: ``shear_extra`` that apply_supports put there for them (T_S); see
    #: :func:`_passive_form`
    passive: tuple | None = None
    passive_shear: np.ndarray | None = None
    #: (ground, x, y_base) of the interior slice boundaries, for the
    #: interslice strength check of Morgenstern--Price roots
    #: (:data:`MP_INTERSLICE_STRENGTH`); None when not built by build_slices.
    sides: tuple | None = None

    @property
    def drive_sin(self) -> np.ndarray:
        """Factor of the slice weight in the moment equation about the circle
        centre, divided by R: ``(x_mid - xc)/R`` (signed), i.e. the weight acts
        on the slice centreline and the base shear at the radius R, as in
        Bishop (1955) and Fredlund & Krahn (1977).  With chord bases the
        chord-exact alternative ``sin_a`` (shear arm = distance to the chord)
        differs by O((b/R)^2); Slide's solved #065/#069 (9 slices of 40 ft,
        R = 173-280 ft) follow the published form to 5 digits (1 Dec 2026).
        Non-circular surfaces: ``sin_a``."""
        return self.sin_a if self.arm is None else self.arm

    @property
    def c_force(self) -> np.ndarray:
        """Cohesive base resistance per slice, c'l, plus any passive support shear."""
        cf = self.cohesion * self.dl
        return cf if self.shear_extra is None else cf + self.shear_extra

    @property
    def dl(self) -> np.ndarray:
        """Base length of each slice: the chord, ``b / cos(alpha)``."""
        return self.b / self.cos_a

    @property
    def driving(self) -> np.ndarray:
        """W sin(alpha): the standard driving term."""
        return self.weight * self.sin_a


@dataclass
class PointLoad:
    """Concentrated external load on the sliding mass.
    ``fx``/``fy`` are the force components in the global frame (kN per m run;
    ``fy`` positive **upwards**, standard sign convention).  ``x`` is the
    point of application; loads are assigned to the slice containing ``x``.
    """
    fx: float
    fy: float
    x: float
    y: float
    #: "support_normal": the normal part of a PASSIVE support, used by the
    #: methods that keep the T_N / T_S decomposition (Spencer, GLE); see
    #: reinforcement.apply_supports and :func:`_passive_form`
    role: str = ""


@dataclass
class CrackInfo:
    """Geometry of the vertical tension crack truncating a slip surface."""
    x: float            # x of the vertical crack face
    y_arc: float        # y where the arc meets the crack (bottom of crack)
    y_top: float        # ground surface elevation at the crack
    side: str           # "right" (crest, left-facing slope) or "left"

    @property
    def depth(self) -> float:
        return self.y_top - self.y_arc

    def water_resultant(self, gamma_w: float = 9.81) -> tuple[float, float]:
        """(|U|, y of application) of the hydrostatic force on a full crack."""
        h = self.depth
        return 0.5 * gamma_w * h * h, self.y_arc + h / 3.0


def truncate_at_crack(
    ground,
    circle: Circle,
    interval: tuple[float, float],
):
    """Truncate the slip interval at the tension crack, if the model has one.

    Two crack definitions are supported:

    * ``ground.crack_line`` -- Slide's own definition.  A polyline gives the
      bottom of the crack zone; the arc is truncated where it crosses that line
      on the crest (back-scarp) side, and the crack face runs vertically from
      there to the ground surface.
    * ``ground.crack_depth`` -- a constant depth below the surface, used when no
      polyline is available (the Craig-formula depth of VRP-02).

    Returns ``(interval, CrackInfo | None)``; ``interval`` is unchanged when no
    truncation applies.
    """
    x0, x1 = interval
    line = ground.y_crack if ground.crack_line is not None else None
    h = ground.crack_depth
    if line is None and h is None:
        return interval, None

    if line is not None:
        def gap(x):
            """Arc elevation minus crack-bottom elevation (positive = inside soil)."""
            x = np.asarray(x, dtype=float)
            return circle.y_lower(x) - ground.y_crack(x)
    else:
        def gap(x):
            x = np.asarray(x, dtype=float)
            return (ground.y_top(x) - circle.y_lower(x)) - h

    n = 600
    xs = np.linspace(x0, x1, n + 1)
    g = gap(xs)

    comp = getattr(circle, "composite", False) and isinstance(getattr(circle, "circle", None),
                                                              Circle)
    if line is not None and (isinstance(circle, Circle) or comp):
        cxs = ground.crack_line[:, 0]
        cys = ground.crack_line[:, 1]
        cx0, cx1 = float(cxs[0]), float(cxs[-1])
        if comp:
            arc, bx, by = circle.circle, circle.bottom[:, 0], circle.bottom[:, 1]

            def ylow(x):
                # CompositeSurface.y_lower: np.maximum(arc, bottom), NaN kept
                # (scalar path 2 Dec 2026, same values)
                a_ = _y_lower_scalar(arc, x)
                b_ = float(np.interp(x, bx, by))
                if a_ != a_ or b_ != b_:
                    return float("nan")
                return a_ if a_ >= b_ else b_
        else:
            def ylow(x):
                return _y_lower_scalar(circle, x)

        def gap1(x):
            """``gap`` at one float: the same values (scalar ``y_lower``, the
            same ``np.interp``), without the array round trips."""
            if x + 1e-12 < cx0 or x - 1e-12 > cx1:
                return float("nan")
            return ylow(x) - float(np.interp(x, cxs, cys))
    else:
        def gap1(x):
            return float(gap(np.array([x]))[0])

    def bisect(xa, xb):
        # gap evaluated once per step (until 29 Nov 2026 twice; same result)
        ga = gap1(xa)
        for _ in range(44):
            xm = 0.5 * (xa + xb)
            gm = gap1(xm)
            if gm * ga <= 0.0:
                xb = xm
            else:
                xa, ga = xm, gm
        return 0.5 * (xa + xb)

    # sign changes of the sampled gap (vectorised 2 Dec 2026; same tests,
    # same order)
    with np.errstate(invalid="ignore"):
        hit = (np.isfinite(g[:-1]) & np.isfinite(g[1:])
               & ((g[:-1] == 0.0) | (g[:-1] * g[1:] < 0.0)))
    crossings = [bisect(xs[i], xs[i + 1]) for i in np.flatnonzero(hit)]
    if not crossings:
        return interval, None

    if ground.slide_sign < 0.0:
        x_star = max(crossings)   # back scarp is on the +x side
        new_iv = (x0, x_star)
        side = "right"
    else:
        x_star = min(crossings)
        new_iv = (x_star, x1)
        side = "left"
    y_top = float(ground.y_top(np.array([x_star]))[0])
    y_arc = float(circle.y_lower(x_star))
    if y_top - y_arc < 1e-6:
        return interval, None
    return new_iv, CrackInfo(x=x_star, y_arc=y_arc, y_top=y_top, side=side)


def in_crack_zone(ground, surface, interval: tuple[float, float], n: int = 201) -> bool:
    """True when the whole slip surface lies inside the tension-crack zone.

    :func:`truncate_at_crack` replaces the part of a surface inside the crack
    zone by a vertical crack.  A surface that never leaves the zone would be
    crack along its whole length and has no sliding base, so it is not a
    candidate surface.  Without this test such a surface was analysed with the
    full strength of the cracked soil (Verification Problem #73: a shallow
    circle wholly inside a clay fill declared cracked to its full depth gave
    0.99 against a published 1.76; corrected 27 Nov 2026).
    """
    if ground.crack_line is None and ground.crack_depth is None:
        return False
    xs = np.linspace(interval[0], interval[1], n)[1:-1]
    y = surface.y_lower(xs)
    if ground.crack_line is not None:
        yc = ground.y_crack(xs)
        return bool(np.all(np.isfinite(yc) & (y > yc)))
    return bool(np.all(ground.y_top(xs) - y < ground.crack_depth))


def _merge_close(cuts: np.ndarray, tol: float) -> np.ndarray:
    """Sorted cut points with points closer than ``tol`` merged; the two end
    points are kept exactly."""
    out = [float(cuts[0])]
    for c in cuts[1:-1]:
        if c - out[-1] > tol and cuts[-1] - c > tol:
            out.append(float(c))
    out.append(float(cuts[-1]))
    return np.array(out)


#: Vectorised single-piece slices in ponded_loads (speed only; False = the
#: per-slice loop for every slice, same values).
PONDED_FAST_PATH = True


def ponded_loads(ground, sl: SliceSet, surface=None) -> list[PointLoad]:
    """Hydrostatic load of water standing above the ground surface, per slice.

    A (near-)vertical ground face (a piece narrower than 1e-6 of the slice
    width) is loaded with the exact hydrostatic thrust on its part above the
    slip surface (``surface.y_lower`` when ``surface`` is given), applied at
    the centroid of the pressure triangle/trapezium (1 Dec 2026, #092-1);
    the midpoint rule would put the whole face's thrust at its mid-height.

    Where the water table lies above the ground, the water presses on the
    ground surface with ``p = gamma_w * (y_w - g)``, normal to the surface.
    On a slice of width ``b`` whose top has slope ``g'`` the resultant of that
    pressure is
        vertical   F_y = -p b         (downward)
        horizontal F_x =  p g' b      (pushes into a rising surface)
    evaluated at the slice centre and applied at the top of the slice
    (midpoint rule, the same rule the slice weight and the base pore pressure
    use).  The pore pressure on the slice base is already hydrostatic from the
    same water table (``Ground.pore_pressure_at``), so the water is counted
    once on the base and once on the top, which is the total-stress statement
    of buoyancy: for a fully submerged mass the result equals the dry analysis
    with buoyant unit weight ``gamma - gamma_w`` (exact for the vertical
    slice equilibrium, O(b^2) for the moment of the horizontal part; tested).
    Until 27 Nov 2026 the base pore pressure was applied without this load,
    which biased ponded models low, and such models were then refused.
    """
    # same rule as Ground.pore_pressure_at: an ru model overrides the water table
    ru = ground.pwp_ratio if ground.ru_override is None else ground.ru_override
    if ground.phreatic is None or ru is not None:
        return []
    x = sl.x_mid
    xs, ys = ground.surface[:, 0], ground.surface[:, 1]
    # a slice is wet if its centre or either side is under water (the water's
    # edge may fall inside a slice whose centre is dry; 1 Dec 2026, #069)
    xe = np.concatenate([x - 0.5 * sl.b, x[-1:] + 0.5 * sl.b[-1:]])
    he = ground.y_water(xe) - ground.y_top(xe)
    wet = (ground.y_water(x) - sl.y_top > 1e-9) | (he[:-1] > 1e-9) | (he[1:] > 1e-9)
    if not np.any(wet):
        # No slice centre is under water, but a ground piece between corners
        # may be: water standing against a vertical face at the end of the
        # sliding mass (#092-1: wall face x = 6 under 3 m of water, a piece
        # 2e-8 m wide).  Until 1 Dec 2026 this early exit dropped that thrust
        # (42 kN, Bishop 0.848 against Slide's 1.037 on Slide's circle).
        x0, x1 = x[0] - 0.5 * sl.b[0], x[-1] + 0.5 * sl.b[-1]
        k = np.flatnonzero((xs[1:] > x0) & (xs[:-1] < x1))
        if k.size == 0:
            return []
        xm_ = 0.5 * (np.maximum(xs[k], x0) + np.minimum(xs[k + 1], x1))
        low_ = np.minimum(ys[k], ys[k + 1])     # a face is wet if its foot is
        if not np.any(ground.y_water(xm_) - low_ > 1e-9):
            return []
    out = []
    wx = ground.phreatic[:, 0]
    # Per slice, piece by piece between the corners of the ground and of the
    # water surface inside it (slices no longer end at ground corners, 30 Nov
    # 2026), and at the points where the water surface meets the ground
    # (1 Dec 2026).  On each piece both lines are straight and the piece is
    # wholly under water or wholly dry, so the pressure is linear along it:
    # its resultant is the mean end pressure times the width, applied at the
    # centroid of the pressure trapezium.  Until 1 Dec 2026 the pressure at
    # the piece midpoint was used, which is wrong where the water's edge lies
    # inside the piece (#069: 762 lb of water on a slice carrying 5000 lb;
    # all methods 1.3 % low on Slide's circle).
    # Speed-up (2 Dec 2026): a slice with no ground or water-table corner
    # inside it is one piece; its quantities are computed for all such slices
    # at once with the same elementwise operations as the loop below (same
    # values, tests/test_ponded.py), and the loop takes them from there unless
    # the water's edge crosses the piece or the piece is a vertical face.
    XL, XR = x - 0.5 * sl.b, x + 0.5 * sl.b
    one = ~(((xs[None, :] > XL[:, None] + 1e-9) & (xs[None, :] < XR[:, None] - 1e-9)).any(1)
            | ((wx[None, :] > XL[:, None] + 1e-9) & (wx[None, :] < XR[:, None] - 1e-9)).any(1))
    XM = 0.5 * (XL + XR)
    I1 = np.clip(np.searchsorted(xs, XM, side="right") - 1, 0, len(xs) - 2)
    SL1 = (ys[I1 + 1] - ys[I1]) / np.where(xs[I1 + 1] > xs[I1], xs[I1 + 1] - xs[I1], 1.0)
    HA1 = ground.y_water(XL) - (ys[I1] + SL1 * (XL - xs[I1]))
    HB1 = ground.y_water(XR) - (ys[I1] + SL1 * (XR - xs[I1]))
    BW1 = XR - XL
    HWP1 = ground.y_water(XM) - ground.y_top(XM)
    fast = (one & ((HA1 > 1e-12) == (HB1 > 1e-12))
            & ~((BW1 < 1e-6 * sl.b) & (xs[I1 + 1] - xs[I1] < 1e-6 * sl.b)) & PONDED_FAST_PATH)
    for k in range(x.size):
        if one[k] and not wet[k]:
            continue
        if fast[k]:
            if not HWP1[k] > 1e-9:
                continue
            pa = ground.gamma_w * max(float(HA1[k]), 0.0)
            pb = ground.gamma_w * max(float(HB1[k]), 0.0)
            if pa + pb <= 0.0:
                continue
            F = 0.5 * (pa + pb) * BW1[k]
            xa = XL[k]
            xcen = xa + BW1[k] * (pa + 2.0 * pb) / (3.0 * (pa + pb))
            ycen = ys[I1[k]] + SL1[k] * (xcen - xs[I1[k]])
            out.append(PointLoad(fx=float(F * SL1[k]), fy=float(-F),
                                 x=float(xcen), y=float(ycen), role="ponded"))
            continue
        xl, xr = x[k] - 0.5 * sl.b[k], x[k] + 0.5 * sl.b[k]
        inner = xs[(xs > xl + 1e-9) & (xs < xr - 1e-9)]
        if inner.size == 0 and not wet[k]:
            continue
        winner = wx[(wx > xl + 1e-9) & (wx < xr - 1e-9)]
        cuts = np.unique(np.concatenate([[xl], inner, winner, [xr]]))
        xm = 0.5 * (cuts[:-1] + cuts[1:])
        i = np.clip(np.searchsorted(xs, xm, side="right") - 1, 0, len(xs) - 2)
        slope = (ys[i + 1] - ys[i]) / np.where(xs[i + 1] > xs[i], xs[i + 1] - xs[i], 1.0)
        # water depth at the piece ends, on the piece's own ground line (a
        # piece end on a vertical face would be ambiguous through y_top)
        ha = ground.y_water(cuts[:-1]) - (ys[i] + slope * (cuts[:-1] - xs[i]))
        hb = ground.y_water(cuts[1:]) - (ys[i] + slope * (cuts[1:] - xs[i]))
        cross = (ha > 1e-12) != (hb > 1e-12)
        if np.any(cross):
            xc_ = (cuts[:-1][cross]
                   + (cuts[1:] - cuts[:-1])[cross] * ha[cross] / (ha[cross] - hb[cross]))
            cuts = np.unique(np.concatenate([cuts, xc_]))
            # merge a crossing that coincides with a corner (#069: the water
            # table's vertex is its intersection with the ground)
            cuts = _merge_close(cuts, 1e-9 * max(1.0, sl.b[k]))
            xm = 0.5 * (cuts[:-1] + cuts[1:])
            i = np.clip(np.searchsorted(xs, xm, side="right") - 1, 0, len(xs) - 2)
            slope = (ys[i + 1] - ys[i]) / np.where(xs[i + 1] > xs[i], xs[i + 1] - xs[i], 1.0)
            ha = ground.y_water(cuts[:-1]) - (ys[i] + slope * (cuts[:-1] - xs[i]))
            hb = ground.y_water(cuts[1:]) - (ys[i] + slope * (cuts[1:] - xs[i]))
        bw = np.diff(cuts)
        yt = ground.y_top(xm)
        hwp = ground.y_water(xm) - yt
        # a vertical face is a ground segment (not merely a short piece)
        vert = (bw < 1e-6 * sl.b[k]) & (xs[i + 1] - xs[i] < 1e-6 * sl.b[k])
        foot = np.where(vert, np.minimum(ys[i], ys[i + 1]), yt)
        done_faces = set()      # a face cut into pieces gets its thrust once
        for j in np.flatnonzero((hwp > 1e-9) | (vert & (ground.y_water(xm) - foot > 1e-9))):
            if vert[j]:
                if int(i[j]) in done_faces:
                    continue
                done_faces.add(int(i[j]))
                # vertical face between ground corners i, i+1
                ya, yb = ys[i[j]], ys[i[j] + 1]
                lo, hi = min(ya, yb), max(ya, yb)
                if surface is not None:
                    lo = max(lo, float(surface.y_lower(float(xm[j]))))
                yw = float(ground.y_water(np.array([xm[j]]))[0])
                hi = min(hi, yw)
                if hi <= lo:
                    continue
                d_lo, d_hi = yw - lo, yw - hi
                F = 0.5 * ground.gamma_w * (d_lo ** 2 - d_hi ** 2)
                # centroid of the pressure diagram, measured up from lo
                y_c = lo + (hi - lo) * (d_lo + 2.0 * d_hi) / (3.0 * (d_lo + d_hi))
                out.append(PointLoad(fx=float(np.sign(yb - ya) * F), fy=0.0,
                                     x=float(xm[j]), y=float(y_c)))
                continue
            pa = ground.gamma_w * max(float(ha[j]), 0.0)
            pb = ground.gamma_w * max(float(hb[j]), 0.0)
            if pa + pb <= 0.0:
                continue
            F = 0.5 * (pa + pb) * bw[j]
            xa = cuts[j]
            xcen = xa + bw[j] * (pa + 2.0 * pb) / (3.0 * (pa + pb))
            ycen = ys[i[j]] + slope[j] * (xcen - xs[i[j]])
            out.append(PointLoad(fx=float(F * slope[j]), fy=float(-F),
                                 x=float(xcen), y=float(ycen), role="ponded"))
    return out


def crack_water_height(ground, crack: CrackInfo) -> float:
    """Height of the water standing in a partly filled crack above its bottom
    (0 for a dry crack), clipped to [0, crack depth]; see
    ``Ground.crack_water_level``.  The hydrostatic force is then
    gamma_w h^2 / 2 at h/3 above the crack bottom, as for a full crack
    (planar-sliding form: Hoek & Bray; Priest 1993)."""
    lvl = getattr(ground, "crack_water_level", None)
    if lvl is None:
        return 0.0
    kind, val = lvl
    if kind == "depth":
        h = float(val)
    elif kind == "fraction":
        # a fraction of the crack's depth (brink format 0.6; SLOPE/W's
        # PctFilledWithWater), 15 Dec 2026
        h = float(val) * crack.depth
    elif kind == "line":
        line = np.asarray(val, dtype=float)
        h = float(np.interp(crack.x, line[:, 0], line[:, 1])) - crack.y_arc
    elif kind == "intersect":
        u = float(np.asarray(ground.pore_pressure_at(np.array([crack.x]),
                                                     np.array([crack.y_arc])))[0])
        h = u / ground.gamma_w
    else:
        raise ValueError(f"unknown crack water level {kind!r}")
    return min(max(h, 0.0), crack.depth)


def crack_loads(ground, crack: CrackInfo) -> list[PointLoad]:
    """Hydrostatic load of the water in a crack, as a horizontal point load:
    full (``ground.crack_water``) or partly filled (``crack_water_level``)."""
    if crack is None:
        return []
    if ground.crack_water:
        U, y_app = crack.water_resultant(ground.gamma_w)
    else:
        h = crack_water_height(ground, crack)
        if not h > 0.0:
            return []
        U, y_app = 0.5 * ground.gamma_w * h * h, crack.y_arc + h / 3.0
    # water pushes the sliding mass away from the crack face
    fx = -U if crack.side == "right" else U
    return [PointLoad(fx=fx, fy=0.0, x=crack.x, y=y_app)]


@dataclass
class LoadSet:
    """Per-slice vertical loads and net moment of external loads about O."""
    v_add: np.ndarray      # downward-positive weight added per slice (kN/m)
    h_per_slice: np.ndarray  # horizontal force per slice, +x (kN/m)
    q_sum: float           # total external horizontal force, +x (kN/m)
    m_drive: float         # external driving moment about O (kN m/m), + when aiding sliding


def _drive_arm(sl: SliceSet, y, circle):
    """Driving moment arm of a horizontal force ``fx`` (+x) acting at height ``y``.

    About the circle centre a horizontal force has the anticlockwise moment
    ``(yc - y) * fx``.  A mass sliding toward +x (``slide_sign = +1``) rotates
    anticlockwise, so that moment drives it; a mass sliding toward -x rotates
    clockwise and the sign flips.  Hence the driving arm is
    ``slide_sign * (yc - y)``.

    Until 27 Nov 2026 the arm was ``(y - yc)`` for both facings: correct for a
    slope descending to the left, *wrong in sign* for one descending to the
    right.  On right-facing slopes every horizontal force -- seismic, water in
    a tension crack, horizontal point loads, active supports -- was applied
    with the opposite moment in Bishop, Fellenius, Spencer and GLE (Janbu,
    force equilibrium only, was unaffected).  Found by a mirror test: a slope
    and its mirror image must give the same factor of safety
    (tests/test_mirror_symmetry.py).
    """
    return sl.slide_sign * (circle.yc - np.asarray(y, dtype=float))


def _seismic_terms(sl: SliceSet, circle, kh: float):
    """Pseudo-static seismic body force, per slice.

    A horizontal acceleration ``kh * g`` directed toward the slope's toe puts a
    force ``kh * W_i`` at the slice centroid, in the direction of sliding.  The
    sign follows the ``sin(alpha)`` convention of :class:`SliceSet` (positive
    ``sin(alpha)`` is the sliding direction), so the force is destabilising and
    its moment about the circle centre adds to the driving term.

    Returns ``(fx, q_sum, m_drive)``: the per-slice force in the global +x frame,
    its total, and its moment about the circle centre (positive when driving).
    """
    n = sl.n_slices
    if kh == 0.0 or n == 0:
        return np.zeros(n), 0.0, 0.0
    # ``sin(alpha)`` in this code base is *not* a reliable pointer to the
    # sliding direction (it signs the base inclination, and both facings can
    # give a positive mean).  The geometry's facing does: slide_sign = -1 means
    # the ground descends to the left, so the mass slides toward -x.
    fx = sl.slide_sign * kh * sl.weight
    m_drive = 0.0
    if circle is not None and sl.y_centroid is not None:
        m_drive = float(np.sum(_drive_arm(sl, sl.y_centroid, circle) * fx))
    return fx, float(np.sum(fx)), m_drive


#: Point loads whose vertical part takes its moment about the circle centre
#: at the load's own x, not at the mid-x of its slice (2 Dec 2026; see
#: _loads_by_slice).  Checked on Slide's solved circles: #058 (active
#: anchors) 1.44765 vs 1.44769 (mid-x: 1.44454); #087-1 (passive
#: geotextiles) 1.04039 vs 1.04029 (mid-x: 1.03982).  Ponded water is NOT
#: included: Slide treats it as slice weight (#065 2.71655 vs 2.71949 with
#: the mid-x arm, 2.72226 with the exact one; #069 2.01055 vs 2.01064, exact
#: 2.01260; the full batch with it moved #066 by +0.5 %).
EXACT_ARM_ROLES = {"", "support", "passive", "support_normal"}


def _loads_by_slice(sl: SliceSet, loads, circle, kh: float = 0.0,
                    distributed=None) -> LoadSet:
    """Bin external point loads onto slices and add the pseudo-static seismic force.

    Slice edges are reconstructed from ``x_mid`` and ``b`` rather than assumed
    uniform: with boundary-aligned slicing the slices are not equally wide, and
    a load assigned to the wrong slice would perturb the moment balance.
    """
    n = sl.n_slices
    v_add = np.zeros(n)
    h_arr = np.zeros(n)
    q_sum = 0.0
    m_drive = 0.0

    if kh != 0.0:
        fx, q, m = _seismic_terms(sl, circle, kh)
        h_arr = h_arr + fx
        q_sum += q
        m_drive += m

    if distributed:
        # integrate each trapezoidal surface load over every slice it covers
        edges_d = np.empty(n + 1)
        edges_d[0] = sl.x_mid[0] - 0.5 * sl.b[0]
        edges_d[1:] = sl.x_mid + 0.5 * sl.b
        for dl in distributed:
            ux, uy = dl.unit()
            for i in range(n):
                a = max(edges_d[i], dl.x_lo)
                b = min(edges_d[i + 1], dl.x_hi)
                if b - a <= 1e-12:
                    continue
                xm = 0.5 * (a + b)
                q = float(dl.intensity(np.array([xm]))[0])
                F = q * (b - a)
                if F == 0.0:
                    continue
                # the load acts on the ground surface at that x
                yg = float(sl.y_top[i])
                fy_ = F * uy          # positive up
                fx_ = F * ux
                v_add[i] += -fy_      # downward load adds weight
                h_arr[i] += fx_
                q_sum += fx_
                if circle is not None and hasattr(circle, "yc"):
                    m_drive += float(_drive_arm(sl, yg, circle)) * fx_

    if not loads:
        return LoadSet(v_add, h_arr, q_sum, m_drive)

    edges = np.empty(n + 1)
    edges[0] = sl.x_mid[0] - 0.5 * sl.b[0]
    edges[1:] = sl.x_mid + 0.5 * sl.b
    for ld in loads:
        i = int(np.searchsorted(edges, ld.x, side="right")) - 1
        i = min(max(i, 0), n - 1)
        if ld.fy != 0.0:
            v_add[i] += -ld.fy          # fy positive up -> downward weight
        if ld.fx != 0.0:
            h_arr[i] += ld.fx
            q_sum += ld.fx
        # Horizontal loads act through their own elevation; vertical loads enter
        # through the slice weight (their moment arm is then x - xc, which the
        # sum(W sin a) term already carries).  The moment is only meaningful for
        # a circular surface, whose centre is the reference point; on a general
        # surface it is not used (the force methods take q_sum instead).
        if circle is not None and hasattr(circle, "yc"):
            m_drive += float(_drive_arm(sl, ld.y, circle)) * ld.fx
            # The slice weight term carries the vertical part with the arm of
            # the slice's mid-x; the load acts at its own x.  On a circle the
            # difference is added here so that the load's moment about the
            # centre is exact (2 Dec 2026, #058 specified circle: two active
            # anchors with 13681 kN vertical parts, 0.17-0.23 m off their
            # slices' mid-x; Slide's moment is the exact one, ours was 1 %
            # short, Bishop -0.2 %).  Composite surfaces keep their own arms.
            if (ld.fy != 0.0 and ld.role in EXACT_ARM_ROLES
                    and not getattr(circle, "composite", False)
                    and getattr(circle, "general", False) is False):
                m_drive += (-ld.fy) * sl.slide_sign * (float(sl.x_mid[i]) - ld.x)
    return LoadSet(v_add, h_arr, q_sum, m_drive)


#: A surface whose total driving moment (circles) or driving force
#: (non-circular surfaces) is below this value, in kN m/m or kN/m, is not
#: analysed (Slide2 help, "Summary of Error Codes", -108: "to stop extremely
#: high safety factors from tiny driving forces").  The Slide verification
#: batch has applied it since 3 Dec 2026 (run_slim_batch.DRIVING_MIN); brink's
#: own analyses since 16 Dec 2026 (issue #11's benchmark: an agent's model with
#: the failure direction reversed gave Bishop 7.2e15, reported as converged).
DRIVING_MIN = 0.1


def driving_term(sl: SliceSet, circle, loads=None, kh: float = 0.0, distributed=None) -> float:
    """The total driving moment about the centre (circles and composite
    surfaces) or the driving force of the horizontal balance (non-circular
    surfaces) of a sliding mass, with every external load; the quantity of
    Slide's check -108 (see :data:`DRIVING_MIN`), computed as the Slide batch
    computes it."""
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld is not None else 0.0)
    is_circ = isinstance(circle, Circle) or getattr(circle, "composite", False)
    if is_circ:
        return float(circle.R * np.sum(w * sl.drive_sin) + (ld.m_drive if ld is not None else 0.0))
    return float(np.sum(w * sl.sin_a / sl.cos_a) + (ld.q_sum * sl.slide_sign if ld is not None else 0.0))


#: compiled slicing (_kernels.column_weight, webster_alloc); False: numpy, for the tests
SLICE_KERNELS = True


def _column_weight(ground: Ground, x: np.ndarray, y_lo: np.ndarray, y_hi: np.ndarray):
    """Unit weight integrated over vertical columns, vectorised over slices.

    Returns ``(weight, y_centroid)``: the column load per unit width (kN/m^2,
    i.e. a stress) and the elevation of its centroid.  The centroid is needed
    for the moment arm of a pseudo-static seismic force.
    """
    x = np.atleast_1d(np.asarray(x, float))
    y_lo = np.atleast_1d(np.asarray(y_lo, float))
    y_hi = np.atleast_1d(np.asarray(y_hi, float))
    n_sample = 24
    if _kernels.HAVE_NUMBA and SLICE_KERNELS:
        # compiled, same operations (1 Jan 2027; tests/test_kernels.py)
        gammas, gsat = ground.unit_weights()
        same = bool(np.array_equal(gammas, gsat))
        ok, w, yc = _kernels.column_weight(
            *ground.region_pack(), gammas, gsat, same,
            np.ascontiguousarray(x if same else ground.y_weight_table(x), dtype=np.float64),
            np.ascontiguousarray(x), np.ascontiguousarray(y_lo), np.ascontiguousarray(y_hi), n_sample)
        if ok:
            return w, yc
    height = y_hi - y_lo
    frac = (np.arange(n_sample) + 0.5) / n_sample
    yy = y_lo[:, None] + height[:, None] * frac[None, :]
    xx = np.repeat(x[:, None], n_sample, axis=1)
    idx = ground.material_at(xx.ravel(), yy.ravel()).reshape(xx.shape)
    gammas, gsat = ground.unit_weights()
    dy = height / n_sample
    if np.array_equal(gammas, gsat):
        dw = gammas[idx] * dy[:, None]
    else:
        # saturated unit weight below the Water Table: the part of each
        # sample interval below it, exactly (30 Nov 2026)
        ywt = ground.y_weight_table(x)
        lo = y_lo[:, None] + height[:, None] * (frac[None, :] - 0.5 / n_sample)
        below = np.clip((ywt[:, None] - lo) / np.where(dy > 0, dy, 1.0)[:, None], 0.0, 1.0)
        dw = (gammas[idx] + below * (gsat[idx] - gammas[idx])) * dy[:, None]
    w = dw.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        yc = np.where(w > 1e-12, (dw * yy).sum(axis=1) / w, 0.5 * (y_lo + y_hi))
    return w, yc


def polyline_in_model(ground: Ground, surface) -> bool:
    """True when a polyline surface lies inside the model: its ends within
    the model's x-range and no point below the lower edge of the External
    Boundary (``ground.bottom``; the model base where that is unknown)."""
    P = getattr(surface, "points", None)
    if P is None:
        return True
    P = np.asarray(P, dtype=float)
    tol = 1e-6 * max(1.0, ground.x_max - ground.x_min)
    if P[0, 0] < ground.x_min - tol or P[-1, 0] > ground.x_max + tol:
        return False
    bot = getattr(ground, "bottom", None)
    xs = np.unique(np.concatenate(
        [P[:, 0]] + ([bot[:, 0][(bot[:, 0] > P[0, 0]) & (bot[:, 0] < P[-1, 0])]]
                     if bot is not None else [])))
    ys = np.interp(xs, P[:, 0], P[:, 1])
    lo = (np.interp(xs, bot[:, 0], bot[:, 1]) if bot is not None
          else np.full(xs.shape, ground.base_y))
    return bool(np.all(ys >= lo - tol))


def surface_ground_interval(ground: Ground, surface):
    """x-interval over which ``surface`` lies below the ground.

    For a circle this is :func:`circle_ground_interval`; for a polyline the
    surface itself already spans its daylight points, so the interval is its own
    x-range, clipped to the modelled domain.
    """
    if isinstance(surface, Circle):
        return circle_ground_interval(ground, surface)
    # A polyline reaching beyond the model's sides or below its lower
    # boundary is outside the model: not a trial surface (30 Nov 2026; until
    # then it was clipped to the domain and analysed, and the optimised block
    # search of #075 ended on such a surface, x -34.8 .. 210.6 in a model
    # 0 .. 160, Spencer 0.081 against 1.167)
    if not polyline_in_model(ground, surface):
        return None
    x0 = float(np.clip(surface.x_entry, ground.x_min, ground.x_max))
    x1 = float(np.clip(surface.x_exit, ground.x_min, ground.x_max))
    if not np.isfinite(x0) or not np.isfinite(x1) or x1 - x0 <= 1e-9:
        return None
    xs = np.linspace(x0, x1, 200)
    if not np.any(ground.y_top(xs) > surface.y_lower(xs)):
        return None
    return (x0, x1)


def _y_lower_scalar(circle: Circle, x: float) -> float:
    """``circle.y_lower`` for one float, without numpy call overhead (same
    operations: clip, ``max(0, .)``, correctly rounded square root)."""
    if not isinstance(circle, Circle):          # polyline surfaces
        return float(circle.y_lower(x))
    d = (x - circle.xc) / circle.R
    d = -1.0 if d < -1.0 else (1.0 if d > 1.0 else d)
    v = 1.0 - d * d
    return circle.yc - circle.R * math.sqrt(v if v > 0.0 else 0.0)


def _interior_edges(ground: Ground) -> np.ndarray:
    """Per polygon vertex k (edge k -> k+1, all regions concatenated): True
    when the edge is shared by two polygons of the SAME material, i.e. not a
    material boundary.  Models made of triangulated cells (#023) have many such
    edges; they are not slice breaks (30 Nov 2026).  Cached on the ground."""
    m = getattr(ground, "_interior_edges", None)
    if m is not None:
        return m
    from collections import Counter
    keys = []
    for reg in ground.regions:
        P = np.asarray(reg.polygon, dtype=float)
        n = P.shape[0]
        for k in range(n):
            a = (round(float(P[k, 0]), 9), round(float(P[k, 1]), 9))
            b = (round(float(P[(k + 1) % n, 0]), 9), round(float(P[(k + 1) % n, 1]), 9))
            keys.append((reg.material.name, frozenset((a, b))))
    cnt = Counter(keys)
    m = np.array([cnt[k] >= 2 for k in keys], dtype=np.bool_)
    ground._interior_edges = m
    return m


def _boundary_breaks(ground: Ground, circle: Circle, x0: float, x1: float) -> list[float]:
    """x-coordinates inside (x0, x1) where the slip surface crosses a material
    boundary: every polygon edge it crosses, vertical edges included, so that
    a slice base never mixes two materials.

    Since 30 Nov 2026 these are the only geometric breaks, as in Slide's
    solved models (#023, #096, #099_3: slice edges at the crossings, equal
    widths between, none at the corners of the ground or of material
    polygons; adopted by the project owner).  A ground corner inside a slice
    is accounted for in the slice weight (build_slices).  Until then the x of
    every polygon vertex in the interval was a break as well.
    """
    breaks: list[float] = []
    y_band = None
    if isinstance(circle, Circle):
        m_ = 1e-9 * max(1.0, abs(circle.yc) + circle.R)
        y_band = (circle.yc - circle.R - m_, circle.yc + m_)
    is_poly = type(circle) is PolylineSurface
    if _kernels.HAVE_NUMBA and (type(circle) is Circle or is_poly):
        # compiled: same scan and bisection (29 Nov 2026; tests/test_kernels.py;
        # polyline surfaces 30 Nov 2026)
        pk = getattr(ground, "_poly_pack", None)
        if pk is None:
            polys = [np.asarray(r.polygon, dtype=np.float64) for r in ground.regions]
            starts = np.zeros(len(polys) + 1, dtype=np.int64)
            starts[1:] = np.cumsum([p_.shape[0] for p_ in polys])
            allp = np.concatenate(polys)
            pk = (np.ascontiguousarray(allp[:, 0]), np.ascontiguousarray(allp[:, 1]), starts)
            ground._poly_pack = pk
        skip = _interior_edges(ground)
        if is_poly:
            P = circle.points
            breaks = _kernels.boundary_breaks_poly(
                pk[0], pk[1], pk[2], np.ascontiguousarray(P[:, 0]),
                np.ascontiguousarray(P[:, 1]), float(x0), float(x1), skip).tolist()
        else:
            breaks = _kernels.boundary_breaks(pk[0], pk[1], pk[2], float(circle.xc),
                                              float(circle.yc), float(circle.R), float(x0),
                                              float(x1), y_band[0], y_band[1], True,
                                              skip).tolist()
        breaks.sort()
        out: list[float] = []
        for v in breaks:
            if not out or v - out[-1] > 1e-6:
                out.append(v)
        return out
    skip = _interior_edges(ground)
    base_k = 0
    for reg in ground.regions:
        poly = reg.polygon
        base_k += poly.shape[0]
        for k in range(poly.shape[0]):
            if skip[base_k - poly.shape[0] + k]:
                continue                # shared with a polygon of the same material
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % poly.shape[0]]
            if ax == bx:
                # a vertical boundary crossed by the surface: a break at its x
                # (Slide's slices, 30 Nov 2026: edges where the slip surface
                # crosses a material boundary, none at other polygon corners)
                if x0 + 1e-9 < ax < x1 - 1e-9:
                    ys = _y_lower_scalar(circle, float(ax))
                    if min(ay, by) - 1e-9 <= ys <= max(ay, by) + 1e-9:
                        breaks.append(float(ax))
                continue
            lo, hi = (ax, bx) if ax < bx else (bx, ax)
            lo = max(lo, x0)
            hi = min(hi, x1)
            if hi - lo <= 1e-9:
                continue
            if (getattr(circle, "composite", False)
                    and abs(ay - float(circle.y_bottom(ax))) < 1e-9
                    and abs(by - float(circle.y_bottom(bx))) < 1e-9):
                continue      # part of the lower boundary the surface follows
            if y_band is not None:
                # an edge wholly above the centre or wholly below the lowest
                # point of the circle cannot meet the lower arc (no sign
                # change of f; margin for round-off in the interpolation)
                if min(ay, by) > y_band[1] or max(ay, by) < y_band[0]:
                    continue
            xs = np.linspace(lo, hi, 129)
            f = (ay + (by - ay) * (xs - ax) / (bx - ax)) - circle.y_lower(xs)
            sgn = np.sign(f)
            # same selection as the former scalar loop over i
            if isinstance(circle, Circle):
                hits = np.nonzero((sgn[:-1] == 0.0) | (sgn[:-1] * sgn[1:] < 0.0))[0]
            else:
                # a polygon edge that coincides with a stretch of the surface
                # (a weak-layer boundary followed by a non-circular or
                # composite surface) is zero along the stretch: only its end
                # is a break (29 Nov 2026; before, every scan point was one)
                hits = np.nonzero(((sgn[:-1] == 0.0) & (sgn[1:] != 0.0))
                                  | (sgn[:-1] * sgn[1:] < 0.0))[0]
                # an edge that ENDS on the surface (16 Dec 2026, issue #4):
                # the rule above counts an edge starting on the surface but
                # not one ending on it, so a material boundary met at its
                # lower vertex by a surface running along the model base
                # was missed and its slice took one material across both
                # (#077: Bishop 1.4277 on the base, 1.4608 at 1e-6 above)
                if sgn[-2] != 0.0 and sgn[-1] == 0.0 and x0 + 1e-9 < xs[-1] < x1 - 1e-9:
                    breaks.append(float(xs[-1]))
            for i in hits.tolist():
                if True:
                    a, b = float(xs[i]), float(xs[i + 1])
                    fa = float(f[i])
                    for _ in range(40):
                        m = 0.5 * (a + b)
                        fm = (ay + (by - ay) * (m - ax) / (bx - ax)) - _y_lower_scalar(circle, m)
                        if fa * fm <= 0.0:
                            b = m
                        else:
                            a, fa = m, fm
                    xb = 0.5 * (a + b)
                    if x0 + 1e-9 < xb < x1 - 1e-9:
                        breaks.append(float(xb))
    breaks.sort()
    out: list[float] = []
    for v in breaks:
        if not out or v - out[-1] > 1e-6:
            out.append(v)
    return out


#: How the slices of a NON-CIRCULAR surface are shared among the segments
#: between break points (surface vertices, material crossings): "webster"
#: (one slice per segment, then each further slice to the segment with the
#: largest width / (slices + 0.5), the Sainte-Lague / Webster divisor method)
#: or "round" (the rule used for circles, below).  Observed, not documented:
#: of 86 Slide slicings (5 query files of specified surfaces, the critical
#: surfaces of the solved files in slide_runs) Webster reproduces the count
#: of every segment on 60, "round" on 49, largest remainder on 55; 22 fit no
#: proportional rule (mostly critical surfaces of non-circular searches, and
#: #105, where Slide puts no edge at some vertices).  On the specified
#: surfaces #091-2 #2346 and #093-2 #2140 only Webster matches (23 Dec 2026).
NONCIRC_SLICE_ALLOCATION = "webster"


def _webster_alloc(width: np.ndarray, n_slices: int) -> np.ndarray:
    """Slices per segment by the Webster divisor method, at least one each."""
    if _kernels.HAVE_NUMBA and SLICE_KERNELS:
        return _kernels.webster_alloc(np.ascontiguousarray(width, dtype=np.float64), int(n_slices))
    alloc = np.ones(width.size, dtype=int)
    while alloc.sum() < n_slices:
        alloc[int(np.argmax(width / (alloc + 0.5)))] += 1
    return alloc


def _edges_with_breaks(x0: float, x1: float, n_slices: int, breaks,
                       allocation: str = "round") -> np.ndarray:
    """Distribute ``n_slices`` slices over [x0, x1], honouring the break points.
    ``allocation``: "round" (each segment's share rounded, at least one, the
    total fixed on the largest / the widest per slice) or "webster"
    (:data:`NONCIRC_SLICE_ALLOCATION`)."""
    # a break within round-off of an end would make a zero-width slice (#065:
    # the water table meets the arc at the end of the mass, 1 Dec 2026)
    tol = 1e-9 * max(1.0, x1 - x0)
    inner = sorted(b for b in breaks if x0 + tol < b < x1 - tol)
    if not inner:
        return np.linspace(x0, x1, n_slices + 1)
    pts = np.array([x0] + inner + [x1])
    n_gaps = pts.size - 1
    width = np.diff(pts)
    if allocation == "webster":
        alloc = _webster_alloc(width, n_slices)
    elif allocation == "round":
        alloc = np.maximum(1, np.round(width / width.sum() * n_slices).astype(int))
    else:
        raise ValueError(f"unknown slice allocation {allocation!r}")
    while alloc.sum() > n_slices:
        i = int(np.argmax(alloc))
        if alloc[i] <= 1:
            break
        alloc[i] -= 1
    while alloc.sum() < n_slices:
        alloc[int(np.argmax(width / alloc))] += 1
    edges = [float(pts[0])]
    for i in range(n_gaps):
        sub = np.linspace(pts[i], pts[i + 1], int(alloc[i]) + 1)
        edges.extend(float(v) for v in sub[1:])
    return np.array(edges)


def build_slices(
    ground: Ground,
    circle,
    n_slices: int = 50,
    interval: tuple[float, float] | None = None,
    align_boundaries: bool = True,
) -> SliceSet | None:
    """Discretise the sliding mass above ``circle`` into vertical slices.

    ``circle`` may be a :class:`~brink.geometry.Circle` or any surface with
    a ``y_lower(x)`` method, in particular a
    :class:`~brink.geometry.PolylineSurface`.  Everything below the surface
    is surface-agnostic: the base of a slice is the chord between the surface at
    the slice edges, which is the same construction in both cases.
    """

    if interval is None:
        interval = surface_ground_interval(ground, circle)
    if interval is None:
        return None

    # With ``align_boundaries`` (default) slice edges land on material
    # boundaries and on their crossings with the surface, which removes the
    # first-order discretisation error of the slice method on layered slopes.
    x0, x1 = interval
    if x1 - x0 <= 1e-9:
        return None
    if align_boundaries:
        brk = _boundary_breaks(ground, circle, x0, x1)
        if getattr(circle, "composite", False):
            # slice edges on the arc/boundary transitions and boundary vertices
            brk = sorted(set(brk) | set(circle.kinks(x0, x1)))
        pts = getattr(circle, "points", None)
        if pts is not None:
            # the vertices of a polyline surface are slice edges, so that every
            # base chord lies on the surface (until 29 Nov 2026 a chord could
            # cut a kink: #008, vertex at x = 44 between edges 43.5 and 45.1)
            P = np.asarray(pts, dtype=float)
            ang = np.degrees(np.arctan2(np.diff(P[:, 1]), np.diff(P[:, 0])))
            inside = (P[:, 0] > x0 + 1e-9) & (P[:, 0] < x1 - 1e-9)
            if int(inside.sum()) < n_slices:
                # every vertex (10 Dec 2026).  Until then only kinks above
                # 0.5 deg: on Slide's critical #105 surface (30 vertices, some
                # kinks below 0.5 deg) that cut bases across vertices, and with
                # the anisotropic strength a chord's averaged angle changed the
                # strength: Bishop 0.98741 against Slide's 0.97477; with an
                # edge at every vertex, as in Slide's solved file, 0.97477
                kink = np.ones(len(P), bool)
            else:
                # a densely sampled smooth curve (a circle given as a
                # polyline) must not force an edge at every sample point
                kink = np.concatenate([[False], np.abs(np.diff(ang)) > 0.5, [False]])
            vx = [float(v) for v, k in zip(P[:, 0], kink) if k and x0 + 1e-9 < v < x1 - 1e-9]
            if getattr(ground, "weak_layers", None):
                # where the surface joins or leaves a weak layer, also without
                # a kink, so that no base is partly on the layer (9 Dec 2026)
                on = np.zeros(len(P), bool)
                for wl in ground.weak_layers:
                    on |= wl.distance(P[:, 0], P[:, 1]) <= WEAK_LAYER_TOL * max(
                        1.0, float(np.ptp(ground.surface[:, 0])))
                vx += [float(v) for v in P[on, 0] if x0 + 1e-9 < v < x1 - 1e-9]
            brk = sorted(set(brk) | set(vx))
        alloc_rule = "round"
        if pts is not None and not getattr(circle, "composite", False):
            alloc_rule = NONCIRC_SLICE_ALLOCATION
        edges = _edges_with_breaks(x0, x1, n_slices, brk, alloc_rule)
    else:
        edges = np.linspace(x0, x1, n_slices + 1)
    b = np.diff(edges)
    x_mid = 0.5 * (edges[:-1] + edges[1:])
    y_top = ground.y_top(x_mid)

    # The base of a slice in the method of slices is the *chord* between the
    # two arc points at the slice edges, not the arc itself (Fredlund & Krahn
    # 1977; the formulation every commercial code implements).  Using the chord
    # matters at coarse slicing: on the Slide hand-calculation model (7 slices)
    # sampling the arc instead of the chord is 2.7 % low.
    y_at_edges = circle.y_lower(edges)
    dy = np.diff(y_at_edges)
    y_base = 0.5 * (y_at_edges[:-1] + y_at_edges[1:])   # chord midpoint elevation
    chord = np.hypot(b, dy)
    with np.errstate(invalid="ignore", divide="ignore"):
        sin_a = np.where(chord > 1e-12,
                         -ground.slide_sign * dy / np.maximum(chord, 1e-12),
                         0.0)
    sin_a = np.clip(sin_a, -1.0, 1.0)
    cos_a = np.sqrt(np.maximum(1e-12, 1.0 - sin_a * sin_a))
    if np.any(y_top - y_base <= 0):
        keep = (y_top - y_base) > 1e-6
        if keep.sum() < 3:
            return None
        x_mid, b, y_base, y_top = x_mid[keep], b[keep], y_base[keep], y_top[keep]
        sin_a, cos_a = sin_a[keep], cos_a[keep]
    w_col, y_cent = _column_weight(ground, x_mid, y_base, y_top)
    weight = w_col * b
    # A ground corner inside a slice: the weight is the area between the true
    # ground profile and the base chord (Slide's slice weights, exact on
    # #099_3; 30 Nov 2026), summed over the pieces between the corners.
    gx = ground.surface[:, 0]
    xl_ = x_mid - 0.5 * b
    xr_ = x_mid + 0.5 * b
    # only the slices with a corner (1 Jan 2027, speed): the first corner right
    # of the slice's left edge lies left of its right edge
    nxt = np.append(gx, np.inf)[np.searchsorted(gx, xl_ + 1e-9, side="right")]
    for i in np.flatnonzero(nxt < xr_ - 1e-9).tolist():
        inner = gx[(gx > xl_[i] + 1e-9) & (gx < xr_[i] - 1e-9)]
        if inner.size == 0:
            continue
        xs_ = np.concatenate([[xl_[i]], inner, [xr_[i]]])
        xm_ = 0.5 * (xs_[:-1] + xs_[1:])
        bw_ = np.diff(xs_)
        ya_, yb_ = circle.y_lower(np.array([xl_[i], xr_[i]]))
        yc_ = ya_ + (yb_ - ya_) * (xm_ - xl_[i]) / (xr_[i] - xl_[i])
        yt_ = ground.y_top(xm_)
        ok_ = yt_ > yc_
        if not np.any(ok_):
            continue
        wc_, ycen_ = _column_weight(ground, xm_[ok_], yc_[ok_], yt_[ok_])
        wp_ = wc_ * bw_[ok_]
        weight[i] = float(np.sum(wp_))
        if weight[i] > 0:
            y_cent[i] = float(np.sum(wp_ * ycen_) / weight[i])
    pore = ground.pore_pressure_at(x_mid, y_base)
    envelope = ground.envelope_at(x_mid, y_base) if hasattr(ground, "envelope_at") else None
    if not np.all(np.isfinite(pore)):
        # a material's water surface does not extend over this slice: the
        # pore pressure is undefined and no factor of safety is computed
        # (Slide2 help, Add Water Table / Add Piezometric Line)
        return None
    cohesion, tan_phi = ground.strength_at(x_mid, y_base)
    if any(r.material.aniso is not None for r in ground.regions):
        # Anisotropic Linear materials (9 Dec 2026): strength from the angle
        # between the slice base and the bedding (geometry.aniso_linear)
        from .geometry import aniso_linear
        idx = ground.material_at(x_mid, y_base)
        xl_a, xr_a = x_mid - 0.5 * b, x_mid + 0.5 * b
        base_deg = np.degrees(np.arctan2(circle.y_lower(xr_a) - circle.y_lower(xl_a), xr_a - xl_a))
        cohesion = np.array(cohesion, float, copy=True)
        tan_phi = np.array(tan_phi, float, copy=True)
        for k in np.unique(idx[idx >= 0]):
            m_ = ground.regions[int(k)].material
            if m_.aniso is None:
                continue
            sel = idx == k
            c_a, t_a = aniso_linear(m_, base_deg[sel], x_mid[sel], y_base[sel])
            cohesion[sel] = c_a * ground.mult_c
            tan_phi[sel] = t_a * ground.mult_tanphi
    if getattr(ground, "weak_layers", None):
        # bases lying on a weak layer take its strength (Slide2 help, Weak
        # Layer: "Failure surfaces which coincide with a weak layer will use
        # the strength parameters assigned to the weak layer"; 9 Dec 2026)
        xl_b, xr_b = x_mid - 0.5 * b, x_mid + 0.5 * b
        wi = ground.weak_layer_index(xl_b, circle.y_lower(xl_b), xr_b, circle.y_lower(xr_b),
                                     active=getattr(circle, "weak_active", None))
        if np.any(wi >= 0):
            cohesion = np.array(cohesion, float, copy=True)
            tan_phi = np.array(tan_phi, float, copy=True)
            for k in np.unique(wi[wi >= 0]):
                m_ = ground.weak_layers[int(k)].material
                cohesion[wi == k] = m_.c * ground.mult_c
                tan_phi[wi == k] = m_.tan_phi * ground.mult_tanphi
            if envelope is not None:
                envelope = np.array(envelope, float, copy=True)
                envelope[wi >= 0] = np.nan
    if hasattr(ground, "suction_cohesion_at") and getattr(ground, "pore_grid", None) is not None:
        # unsaturated strength (Material.phi_b; 8 Dec 2026): suction from a
        # seepage solution adds (u_a - u_w) tan(phi_b) to the base cohesion
        cohesion = np.asarray(cohesion, float) + ground.suction_cohesion_at(x_mid, y_base)
    arm = None
    if hasattr(circle, "xc") and hasattr(circle, "R") and getattr(circle, "points", None) is None:
        arm = -ground.slide_sign * (x_mid - circle.xc) / circle.R
    xb = (x_mid + 0.5 * b)[:-1]          # interior slice boundaries
    return SliceSet(
        sides=(ground, xb, np.asarray(circle.y_lower(xb), float)),
        arm=arm,
        x_mid=x_mid,
        b=b,
        sin_a=sin_a,
        cos_a=cos_a,
        y_base=y_base,
        y_top=y_top,
        weight=weight,
        pore=pore,
        cohesion=cohesion,
        tan_phi=tan_phi,
        x_left=float(x0),
        x_right=float(x1),
        n_slices=int(x_mid.size),
        y_centroid=y_cent,
        slide_sign=float(ground.slide_sign),
        envelope=envelope,
    )


# --------------------------------------------------------------------------
# Fellenius / Bishop
# --------------------------------------------------------------------------
def general_arms(sl: SliceSet, xo: float, yo: float, R: float | None = None) -> dict:
    """Lever arms about the moment point O = (xo, yo) for a non-circular base.

    General limit equilibrium (Fredlund & Krahn 1977): moments about O of the
    slice weight, the base shear and the total base normal force.  With the
    base chord direction t = (cos a, -s sin a) (s = slide_sign; x to the right)
    and the normal into the mass n = (s sin a, cos a), at the base midpoint B:

    * ``r``: arm of the base shear, (B - O) x t  (resisting; = R cos(d/2) for
      a circle chord, d its central angle);
    * ``a``: driving arm of the weight, s (xo - x);
    * ``g``: driving arm of the total base normal force, s (B - O) x n
      (zero for a circle chord, whose normal passes through the centre).

    Moment equilibrium: sum S r = sum W a + sum (N' + u l) g + M_loads.

    With ``R`` given, a slice whose base is a chord of the circle (its normal
    passes through O) takes the shear arm R, as on a plain circle
    (``SliceSet.drive_sin``).  Not used by the solvers: on composite surfaces
    the chord-exact arms are kept, so that Spencer/GLE stay independent of
    the moment point (1 Dec 2026); a composite surface that never leaves the
    arc then differs from the plain circle by O((b/R)^2).
    """
    s = sl.slide_sign
    tx, ty = sl.cos_a, -s * sl.sin_a
    nx, ny = s * sl.sin_a, sl.cos_a
    dx, dy = sl.x_mid - xo, sl.y_base - yo
    r = dx * ty - dy * tx
    g = s * (dx * ny - dy * nx)
    if R is not None:
        r = np.where(np.abs(g) < 1e-7 * R, R, r)
    return {"r": r, "a": s * (xo - sl.x_mid), "g": g}


def _seismic_normal(sl: SliceSet, circle, kh: float) -> np.ndarray:
    """Component of the pseudo-static seismic force (kh times the slice weight,
    horizontal, in the sliding direction) along the base normal pointing out
    of the mass, per slice.  The Ordinary method resolves every force on a
    slice normal to its base, so N = W cos(a) - kh W sin(a) on a dry slice
    (the method's definition; Fellenius 1936).

    Before 2 Dec 2026 the seismic force entered only the driving moment.
    Slide's #051 (kh = 0.1, Table 51.2) gives 1.145; this form gives 1.1447,
    the former 1.1801.  Supports were already resolved this way (#059)."""
    ldk = _loads_by_slice(sl, None, circle, kh, None)
    return ldk.h_per_slice * sl.slide_sign * sl.sin_a


def _general_solve(sl: SliceSet, circle, method: str, tol: float, max_iter: int,
                   loads, kh, distributed, passive=None) -> Solution:
    """Fellenius or Bishop on a composite surface: moments about the circle
    centre with each slice's own arms (``general_arms``).  Base normals as on a
    circle: Fellenius W cos a - u l; Bishop from vertical slice equilibrium.

    ``passive``: passive supports in the moment form of :func:`_passive_form`
    (their full vectors are already in ``loads``); their moment about the
    point, Pm (driving-positive), is taken off the driving side and put on
    the resisting side: F = (sum S r - Pm) / (driving - Pm)."""
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld else 0.0)
    m_d = ld.m_drive if ld is not None else 0.0
    arm = general_arms(sl, circle.xc, circle.yc)
    r, a, g = arm["r"], arm["a"], arm["g"]
    ca, sa, l, t = sl.cos_a, sl.sin_a, sl.dl, sl.tan_phi
    c_l, ul = sl.c_force, sl.pore * sl.dl
    pm = 0.0
    if passive:
        ldp = _loads_by_slice(sl, passive, circle, 0.0, None)
        pm = float(np.sum(ldp.v_add * a)) + ldp.m_drive

    def driving(n_eff):
        return float(np.sum(w * a) + np.sum((n_eff + ul) * g) + m_d) - pm

    if method == "fellenius":
        n_eff = (w - sl.pore * sl.b) * ca          # as fellenius_solve
        if kh:
            n_eff = n_eff - _seismic_normal(sl, circle, kh)
        d = driving(n_eff)
        if d <= 0:
            return Solution.fail(SolveStatus.NO_DRIVING_MASS)
        f = (float(np.sum(np.maximum(c_l + n_eff * t, 0.0) * r)) - pm) / d
        if not f > 0:
            return Solution.fail(SolveStatus.NON_POSITIVE)
        return Solution(f, SolveStatus.CONVERGED, 1, normals=n_eff)
    f = 1.0
    w_eff = w - sl.pore * l * ca
    def _final_normals(f_):
        n_ = (w_eff - c_l * sa / f_) / (ca + sa * t / f_)
        if GENERAL_FLOOR_VERTICAL_N:
            n_ = np.where(c_l + n_ * t < 0.0, w_eff / ca, n_)
        return n_

    if _kernels.HAVE_NUMBA:
        # compiled iteration: same operations, numpy's summation (2 Dec 2026)
        swa = np.sum(w * a)
        code, fk, itk = _kernels.general_bishop_iter(
            *(np.ascontiguousarray(np.broadcast_to(v, ca.shape), dtype=np.float64)
              for v in (ca, sa, t, w_eff, c_l, ul, r, g)),
            float(swa), float(m_d), float(pm), float(f), float(tol), int(max_iter),
            float(F_TRIVIAL), bool(GENERAL_FLOOR_VERTICAL_N))
        if code == 0:
            return Solution(fk, SolveStatus.CONVERGED, itk, normals=_final_normals(fk))
        if code == 5:
            return Solution.fail(SolveStatus.NO_DRIVING_MASS, itk)
        return Solution.fail(_ITER_FAIL[code], itk)
    for it in range(1, max_iter + 1):
        m_a = ca + sa * t / f
        if np.any(m_a <= 1e-9):
            f *= 1.5
            if f > 1e6:
                return Solution.fail(SolveStatus.M_ALPHA, it)
            continue
        n_eff = (w_eff - c_l * sa / f) / m_a
        if GENERAL_FLOOR_VERTICAL_N:
            # a base whose strength is floored carries no shear: its normal
            # force follows from vertical equilibrium alone (under test)
            n_eff = np.where(c_l + n_eff * t < 0.0, w_eff / ca, n_eff)
        d = driving(n_eff)
        if d <= 0:
            return Solution.fail(SolveStatus.NO_DRIVING_MASS, it)
        # base shear strength floored at zero (STRENGTH_FLOOR)
        f_new = (float(np.sum(np.maximum(c_l + n_eff * t, 0.0) * r)) - pm) / d
        if not np.isfinite(f_new) or f_new <= 0.0:
            return Solution.fail(SolveStatus.NON_POSITIVE, it)
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            if f_new < F_TRIVIAL:
                return Solution.fail(SolveStatus.TRIVIAL_ROOT, it)
            return Solution(f_new, SolveStatus.CONVERGED, it, normals=_final_normals(f_new))
        f = 0.5 * (f + f_new)
    return Solution.fail(SolveStatus.NOT_CONVERGED, max_iter)


#: status of a failed compiled fixed-point iteration (_kernels.bishop_iter)
_ITER_FAIL = {1: SolveStatus.M_ALPHA, 2: SolveStatus.NON_POSITIVE,
              3: SolveStatus.TRIVIAL_ROOT, 4: SolveStatus.NOT_CONVERGED}


def power_curve_secant(env: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear (c, tan phi) equivalent of the power curve at normal stress sigma.

    Power curve (Slide2 help, Power Curve; waviness angle 0):
    ``tau = a (sigma + d)^b + c``.  The secant through ``tau(0)`` is used:
    ``c_eq = tau(0)``, ``tan_eq = (tau(sigma) - tau(0)) / sigma``, so that
    ``c_eq + sigma tan_eq = tau(sigma)`` exactly; at a converged base normal
    stress the shear strength is therefore the envelope's, whatever
    linearisation is iterated (the secant is used because the tangent of
    ``(sigma + d)^b`` with b < 1 is infinite at sigma = -d).  For
    ``sigma <= 0`` the envelope is not extended into tension: ``tau = tau(0)``
    (project assumption).
    """
    a, b, c, d = env[:, 0], env[:, 1], env[:, 2], env[:, 3]
    tau0 = a * np.power(np.maximum(d, 0.0), b) + c
    pos = sigma > 0.0
    s_ = np.where(pos, sigma, 1.0)
    tau = a * np.power(s_ + np.maximum(d, 0.0), b) + c
    tan_eq = np.where(pos, (tau - tau0) / s_, 0.0)
    return tau0, tan_eq


#: Non-linear strength iteration: relative tolerance on the base normal
#: stresses and the maximum number of re-solves.  1e-6 since 30 Nov 2026
#: (was 1e-9): on #044-powercurve (a twentieth of the grid) F changes by
#: 2e-9 (Bishop 0.97283403 both ways, Spencer, GLE, Janbu alike) and the
#: model runs 31 % faster (fewer re-solves of every method per circle).
ENVELOPE_TOL = 1e-6
ENVELOPE_MAX_ITER = 200


def _with_envelope(sl: SliceSet, solve) -> Solution:
    """Solve with power-curve strength by iterating on the base normal stress.

    Each pass replaces the strength of the power-curve slices by its secant
    equivalent at the current normal stress (``power_curve_secant``), solves
    with the given method, and takes the method's own base normal forces
    (``Solution.normals``) as the next normal stresses.  Converged when the
    stresses change by less than ``ENVELOPE_TOL`` (relative): every power-
    curve base then carries exactly the envelope's strength at the normal
    stress of that method's solution.  The start is the Fellenius normal stress
    ``(W cos a - u l) / l``.  Relaxation 0.5 from the 20th pass on.
    """
    from dataclasses import replace
    env = sl.envelope
    nl = np.isfinite(env[:, 0])
    l = sl.dl
    sigma = np.maximum((sl.weight * sl.cos_a - sl.pore * l) / l, 0.0)
    c0, t0 = sl.cohesion.astype(float).copy(), sl.tan_phi.astype(float).copy()
    for k in range(1, ENVELOPE_MAX_ITER + 1):
        c_eq, t_eq = power_curve_secant(env[nl], sigma[nl])
        c_k, t_k = c0.copy(), t0.copy()
        c_k[nl], t_k[nl] = c_eq, t_eq
        sol = solve(replace(sl, cohesion=c_k, tan_phi=t_k, envelope=None))
        if not sol.ok or sol.normals is None:
            return sol
        s_new = np.asarray(sol.normals, dtype=float) / l
        scale = max(1.0, float(np.max(np.abs(s_new[nl])))) if np.any(nl) else 1.0
        if float(np.max(np.abs(s_new[nl] - sigma[nl]), initial=0.0)) <= ENVELOPE_TOL * scale:
            warn = sol.warnings
            if np.any(s_new[nl] < 0.0):
                warn = warn + ("tensile base normal on a power-curve slice: "
                               "strength tau(0) used there",)
            # (the secant strengths hold at this F only: no mp_state, so the
            # equilibrium-curve diagnostic is not offered)
            return replace(sol, warnings=warn, mp_state=None)
        sigma = s_new if k < 20 else 0.5 * (sigma + s_new)
    return Solution.fail(SolveStatus.NOT_CONVERGED, ENVELOPE_MAX_ITER)


#: Compiled power-curve iteration (_kernels.envelope_solve) for the plain
#: case; False = always the Python path (same results, tests/test_speed_identity.py).
ENVELOPE_KERNEL = True
_ENV_METHOD = {"bishop": 0, "janbu_simplified": 1, "fellenius": 2}
_ENV_FAIL = {1: SolveStatus.M_ALPHA, 2: SolveStatus.NON_POSITIVE,
             3: SolveStatus.TRIVIAL_ROOT, 4: SolveStatus.NOT_CONVERGED,
             6: SolveStatus.NO_DRIVING_MASS, 7: SolveStatus.M_ALPHA_BELOW}


def _envelope_fast(sl: SliceSet, method: str, tol, max_iter, circle, loads, kh,
                   distributed, passive) -> "Solution | None":
    """:func:`_with_envelope` for Bishop / Janbu simplified / Ordinary in one
    compiled call (2 Dec 2026, speed only): plain circle, no external loads,
    no seismic load, no supports.  None when that case does not apply."""
    if (not (ENVELOPE_KERNEL and _kernels.HAVE_NUMBA) or loads or kh or distributed
            or passive or sl.passive or sl.shear_extra is not None):
        return None
    if method != "janbu_simplified" and (
            circle is None or type(circle) is not Circle or getattr(circle, "composite", False)
            or getattr(circle, "axis_defined", False)):
        return None
    f64 = lambda v: np.ascontiguousarray(v, dtype=np.float64)  # noqa: E731
    env = sl.envelope
    nl = np.isfinite(env[:, 0])
    n = sl.n_slices
    n_out = np.empty(n)
    code, F, it, tensile = _kernels.envelope_solve(
        _ENV_METHOD[method], f64(sl.cos_a), f64(sl.sin_a), f64(sl.b), f64(sl.weight),
        f64(sl.pore), f64(sl.drive_sin), f64(sl.cohesion), f64(sl.tan_phi),
        f64(env[:, 0]), f64(env[:, 1]), f64(env[:, 2]), f64(env[:, 3]),
        np.ascontiguousarray(nl), float(tol), int(max_iter), float(F_TRIVIAL),
        float(ENVELOPE_TOL), int(ENVELOPE_MAX_ITER),
        float(M_ALPHA_MIN) if M_ALPHA_MIN is not None else 0.0,
        M_ALPHA_MIN is not None and method != "fellenius", n_out)
    if code != 0:
        return Solution.fail(_ENV_FAIL[code], int(it))
    warn = (("tensile base normal on a power-curve slice: strength tau(0) used there",)
            if tensile else ())
    return Solution(float(F), SolveStatus.CONVERGED, int(it), warnings=warn, normals=n_out)


def _passive_form(sl: SliceSet, loads, circle, force_only: bool = False):
    """Passive supports as Slide applies them in Bishop, Ordinary and Janbu
    (1 Dec 2026): the FULL support force acts on its slice (its vertical part
    enters the slice's vertical equilibrium, like any external force), and
    its moment about the centre (Janbu: its horizontal component) is put on
    the RESISTING side, not subtracted from the driving side.  Evidence:
    Slide's #085 (passive tieback) on 300 of its circles, 5th-95th
    percentile 0.00 %; #031-1 (horizontal geotextile) prints "Passive Support
    Moment = 820" = T (yc - y) and no support effect on any slice normal.
    It agrees with the documented F = (resisting + T_N tan(phi) + T_S) /
    driving: T_N tan(phi) arises from the slice equilibrium.  (Until 1 Dec
    2026: T_S as extra base shear, also entering the slice's normal force,
    and T_N as a load: #031-1 +1.0 %.)

    Used by Bishop and Ordinary on plain circles; Janbu, Spencer and GLE keep
    the T_N / T_S decomposition (reinforcement.apply_supports), which is the
    documented formula exactly in force equilibrium.

    Returns (slice set without the T_S shear, loads with the full vectors
    instead of the normal parts, passive loads) or None when the slice set
    has no passive supports or the surface is not a plain circle."""
    if not sl.passive:
        return None
    # moment form: plain circles, and non-circular surfaces about their axis
    # point (2 Dec 2026, user decision: Slide's #091-2 Bishop on its three
    # critical surfaces 0.7746 / 0.845 / 0.858 and on a specified surface
    # 2.5163; this form 0.7747 / 0.8458 / 0.8575 / 2.5162, the T_N/T_S
    # decomposition 0.7720 / 0.8308 / 0.8410 / 2.4650).  Composite surfaces
    # keep the decomposition (no evidence).
    general_axis = (getattr(circle, "general", False) and getattr(circle, "axis_defined", False)
                    and not getattr(circle, "composite", False))
    if not force_only and not general_axis and (
            circle is None or getattr(circle, "composite", False)
            or getattr(circle, "axis_defined", False) or getattr(circle, "general", False)):
        return None
    from dataclasses import replace as _rep
    extra = sl.shear_extra
    if extra is not None and sl.passive_shear is not None:
        extra = extra - sl.passive_shear
        if not np.any(extra):
            extra = None
    sl0 = _rep(sl, shear_extra=extra, passive=None, passive_shear=None)
    ld0 = [q for q in (loads or []) if getattr(q, "role", "") != "support_normal"]
    pas = list(sl.passive)
    return sl0, (ld0 + pas) or None, pas


def _passive_moment(sl: SliceSet, passive, circle) -> float:
    """Driving-positive moment of the passive support forces about the
    centre, divided by R (vertical parts on the slice centreline, as the
    weight; horizontal parts at their point)."""
    ldp = _loads_by_slice(sl, passive, circle, 0.0, None)
    return float(np.sum(ldp.v_add * sl.drive_sin)) + ldp.m_drive / circle.R


def fellenius_solve(sl: SliceSet, loads=None, circle=None, kh: float = 0.0,
                    distributed=None) -> Solution:
    """Ordinary method of slices, with solver status."""
    pf = _passive_form(sl, loads, circle)
    if pf is not None:
        return _fellenius_solve(pf[0], pf[1], circle, kh, distributed, passive=pf[2])
    return _fellenius_solve(sl, loads, circle, kh, distributed)


def _fellenius_solve(sl: SliceSet, loads=None, circle=None, kh: float = 0.0,
                     distributed=None, passive=None) -> Solution:
    if sl.envelope is not None:
        fast = _envelope_fast(sl, "fellenius", 0.0, 1, circle, loads, kh, distributed, passive)
        if fast is not None:
            return fast
        return _with_envelope(sl, lambda s_: _fellenius_solve(s_, loads, circle, kh, distributed,
                                                              passive))
    if getattr(circle, "composite", False) or getattr(circle, "axis_defined", False):
        return _general_solve(sl, circle, "fellenius", 0.0, 1, loads, kh, distributed, passive)
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld else 0.0)
    dl = sl.dl
    # Ordinary method with the pore-water force taken as (W - u b) cos(a) =
    # W cos(a) - u l cos^2(a) (Turnbull & Hvorslev 1967; the "W cos(a) - u l"
    # form is the other published variant).  Slide's Ordinary follows this
    # form: on its 3606 circles of #012 (high pore pressure) median -0.12 %,
    # against -50 % for W cos(a) - u l (1 Dec 2026).
    n_eff = (w - sl.pore * sl.b) * sl.cos_a
    # Support forces are resolved NORMAL to the base (both components), as the
    # Ordinary method resolves forces: Slide's #059 (active tieback) prints
    # on the tieback's slice the base normal W-part plus the full normal
    # projection of the tieback force (8302 against 8299 lb; 1 Dec 2026).
    # Other loads keep the vertical-only path (no evidence for them).
    sup = [q for q in (loads or []) if getattr(q, "role", "") in ("support", "passive")]
    if sup:
        lds = _loads_by_slice(sl, sup, circle, 0.0, None)
        # the vertical part is already in w; add the horizontal part's
        # normal component: n into the mass = (s sin a, cos a), N = -F.n
        n_eff = n_eff - lds.h_per_slice * sl.slide_sign * sl.sin_a
    if kh:
        n_eff = n_eff - _seismic_normal(sl, circle, kh)
    # no friction on a base in tension (NO_TENSION_FRICTION); a mass whose
    # resistance is non-positive before that cutoff is net tensile and not
    # a failing mechanism (project choice, kept from the rule before it)
    # base shear strength floored at zero (STRENGTH_FLOOR)
    resisting = float(np.sum(np.maximum(sl.c_force + n_eff * sl.tan_phi, 0.0)))
    resisting_raw = float(np.sum(sl.c_force + n_eff * sl.tan_phi))
    driving = float(np.sum(w * sl.drive_sin))
    if ld is not None and circle is not None:
        driving += ld.m_drive / circle.R
    if passive:
        P = _passive_moment(sl, passive, circle)
        driving -= P
        resisting -= P
        resisting_raw -= P
    if resisting_raw <= 0.0:
        return Solution.fail(SolveStatus.NON_POSITIVE)
    if driving <= 0:
        # no failing mass: F is undefined, not infinite
        return Solution.fail(SolveStatus.NO_DRIVING_MASS)
    f = resisting / driving
    if not f > 0:
        return Solution.fail(SolveStatus.NON_POSITIVE)
    return Solution(f, SolveStatus.CONVERGED, 1, normals=n_eff)


def fellenius(sl: SliceSet, loads=None, circle=None, kh: float = 0.0,
              distributed=None) -> float:
    """Ordinary method of slices; ``nan`` if not admissible."""
    return fellenius_solve(sl, loads, circle, kh, distributed).F


def bishop(sl: SliceSet, tol: float = 1e-12, max_iter: int = 500, loads=None,
           circle=None, kh: float = 0.0, distributed=None) -> float:
    """Bishop's simplified method; ``nan`` if not admissible (see bishop_solve)."""
    return bishop_solve(sl, tol, max_iter, loads, circle, kh, distributed).F


#: Minimum m_alpha = cos(a) + sin(a) tan(phi)/F at the converged F for Bishop
#: and Janbu (None: no check).  Slide2's "Check m_alpha < 0.2" (model key
#: ``malpha: 1`` in all 250 verification models; error code -112, Slide2
#: help); Slide's #012 rejects with -112 the circle that was our Bishop
#: minimum (1 Dec 2026).
M_ALPHA_MIN: float | None = 0.2

#: The shear strength of a slice base, c'l + N' tan(phi), is floored at zero:
#: tension may reduce the cohesive strength but never make it negative.
#: OBSERVED in Slide's output (1 Dec 2026), fitting all three cases:
#: #087-1 (geotextiles pulling, c' = 0: frictional strength printed 0 where
#: the normal is negative), #023 (a steep cohesive end slice with N' = -966
#: keeps its negative friction because c'l + N' tan(phi) = 299 > 0) and #012
#: (high pore pressure).  Bishop on Slide's circles: #023 median -0.00 %,
#: #087-1 -0.02 %, #012 -0.12 % (p95 0.32 %).  It replaces the first reading
#: of the same observation (no friction where N' + u l < 0; #023 +23 % on
#: Slide's critical circle).  Adopted by the project owner as an observed
#: rule; Bishop, Ordinary and Janbu (also general surfaces); not Spencer/GLE
#: (no evidence; see the report).
STRENGTH_FLOOR = True
NO_TENSION_FRICTION = STRENGTH_FLOOR     # former name, kept for references

#: Bishop on a general (non-circular) surface: a slice whose base strength
#: is floored at zero (STRENGTH_FLOOR) carries no base shear, and its normal
#: force follows from vertical equilibrium alone, N' = (W - u l cos a) / cos a,
#: instead of Bishop's m_alpha form.  On a circle the normal force has no
#: moment about the centre; on a general surface it has (lem.general_arms,
#: arm g), so this changes F.  OBSERVED in Slide (21 Dec 2026, GitHub issue
#: #1): on Slide's surface #3565 of #087-2 the owner's slice query gives
#: N' = -10.49 / -18.19 / -25.88 kN on the three top slices (base 77.8 deg,
#: a geotextile on each), brink's m_alpha form gave -2.87 / -4.98 / -7.08;
#: with this rule Bishop 1.10999 against Slide's 1.10994 (before 1.17556).
#: On Slide's 60 lowest Bishop surfaces of #087-2, #090-2, #093-2, #094-2
#: the median difference fell from +0.25..+1.13% to +0.001..+0.020% (max
#: 0.83%); #091-2, which has no such slices, is unchanged.  Adopted by the
#: project owner on 21 Dec 2026 as an observed rule.
GENERAL_FLOOR_VERTICAL_N = True


def _check_m_alpha(s: "Solution", sl: SliceSet) -> "Solution":
    if M_ALPHA_MIN is None or not s.ok or sl.envelope is not None:
        return s
    m_a = sl.cos_a + sl.sin_a * sl.tan_phi / s.F
    if float(np.min(m_a)) < M_ALPHA_MIN:
        return Solution.fail(SolveStatus.M_ALPHA_BELOW, s.iterations)
    return s


def bishop_solve(sl: SliceSet, tol: float = 1e-12, max_iter: int = 500, loads=None,
                 circle=None, kh: float = 0.0, distributed=None) -> "Solution":
    """Bishop's simplified method (:func:`_bishop_solve`) with the m_alpha
    check (:data:`M_ALPHA_MIN`)."""
    pf = _passive_form(sl, loads, circle)
    if pf is not None:
        return _check_m_alpha(_bishop_solve(pf[0], tol, max_iter, pf[1], circle, kh,
                                            distributed, passive=pf[2]), pf[0])
    return _check_m_alpha(_bishop_solve(sl, tol, max_iter, loads, circle, kh, distributed), sl)


def _bishop_solve(
    sl: SliceSet,
    tol: float = 1e-12,
    max_iter: int = 500,
    loads=None,
    circle=None,
    kh: float = 0.0,
    distributed=None,
    passive=None,
) -> Solution:
    """Bishop's simplified method (fixed point on F).

    Exact vertical equilibrium of each slice is used, i.e. the cohesion term is
    retained in the base normal::

        m_a  = cos a + sin a tan(phi)/F
        N'   = (W - u l cos a - c' l sin a / F) / m_a
        F    = sum(c' l + N' tan(phi)) / sum(W sin a)

    The commonly quoted textbook form ``F = sum[(c'b + (W-ub)tan(phi))/m_a] /
    sum(W sin a)`` drops ``c' l sin a / F`` from ``N'``.  That approximation is
    invisible where cohesion is small next to the slice weight but reaches 10 %
    on a high-cohesion slope (checked against the Slide hand calculation, whose
    published hand answer it reproduces to 4 decimals).  Slide implements the
    exact form, so this does too.

    ``loads`` adds external forces and ``kh`` a pseudo-static seismic coefficient.
    """
    if sl.envelope is not None:
        fast = _envelope_fast(sl, "bishop", tol, max_iter, circle, loads, kh, distributed,
                              passive)
        if fast is not None:
            return fast
        return _with_envelope(sl, lambda s_: _check_m_alpha(
            _bishop_solve(s_, tol, max_iter, loads, circle, kh, distributed, passive), s_))
    if getattr(circle, "composite", False) or getattr(circle, "axis_defined", False):
        return _general_solve(sl, circle, "bishop", tol, max_iter, loads, kh, distributed, passive)
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld else 0.0)
    driving = float(np.sum(w * sl.drive_sin))
    if ld is not None and circle is not None:
        driving += ld.m_drive / circle.R
    # passive supports: their moment goes to the resisting side (_passive_form)
    P = _passive_moment(sl, passive, circle) if passive else 0.0
    driving -= P
    if driving <= 0:
        # no failing mass: F is undefined, not infinite
        return Solution.fail(SolveStatus.NO_DRIVING_MASS)

    ca, sa = sl.cos_a, sl.sin_a
    l = sl.dl
    c_l = sl.c_force
    w_eff = w - sl.pore * l * ca
    t = sl.tan_phi
    resist_c = c_l

    # Seed from Fellenius when it is admissible; it can legitimately be
    # non-positive (high pore pressure) on a surface where Bishop is fine.
    f = _fellenius_solve(sl, loads, circle, kh, None, passive).F
    f = f if np.isfinite(f) else 1.0
    if _kernels.HAVE_NUMBA and not passive:
        # compiled iteration: same operations, numpy's summation (29 Nov 2026)
        code, fk, itk = _kernels.bishop_iter(
            *(np.ascontiguousarray(v, dtype=np.float64)
              for v in (ca, sa, t, w_eff, resist_c, sl.pore * l)),
            float(driving), float(f), float(tol), int(max_iter), float(F_TRIVIAL))
        if code == 0:
            n_fin = (w_eff - resist_c * sa / fk) / (ca + sa * t / fk)
            if float(np.sum(resist_c + n_fin * t)) - P <= 0.0:
                # net tensile mass before the tension cutoff (see fellenius)
                return Solution.fail(SolveStatus.NON_POSITIVE, itk)
            return Solution(fk, SolveStatus.CONVERGED, itk, normals=n_fin)
        return Solution.fail(_ITER_FAIL[code], itk)
    for it in range(1, max_iter + 1):
        m_a = ca + sa * t / f
        if np.any(m_a <= 1e-9):
            f *= 1.5
            if f > 1e6:
                return Solution.fail(SolveStatus.M_ALPHA, it)
            continue
        n_eff = (w_eff - resist_c * sa / f) / m_a
        # base shear strength floored at zero (STRENGTH_FLOOR)
        f_new = (float(np.sum(np.maximum(resist_c + n_eff * t, 0.0))) - P) / driving
        if not np.isfinite(f_new) or f_new <= 0.0:
            # a non-positive F is not a factor of safety
            return Solution.fail(SolveStatus.NON_POSITIVE, it)
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            # F = 0 is a trivial fixed point of this iteration (N' -> 0 with F
            # when c' = 0); converging onto it is a collapse, not a solution
            if f_new < F_TRIVIAL:
                return Solution.fail(SolveStatus.TRIVIAL_ROOT, it)
            n_fin = (w_eff - resist_c * sa / f_new) / (ca + sa * t / f_new)
            if float(np.sum(resist_c + n_fin * t)) - P <= 0.0:
                return Solution.fail(SolveStatus.NON_POSITIVE, it)
            return Solution(f_new, SolveStatus.CONVERGED, it, normals=n_fin)
        f = 0.5 * (f + f_new)
    # not converged: never return the last iterate
    return Solution.fail(SolveStatus.NOT_CONVERGED, max_iter)


# ------------------------------------------------------------------------------
# Janbu simplified and Janbu corrected
# ------------------------------------------------------------------------------
def janbu_simplified(sl: SliceSet, tol: float = 1e-12, max_iter: int = 500,
                     loads=None, circle=None, kh: float = 0.0,
                     distributed=None) -> float:
    """Janbu simplified; ``nan`` if not admissible (see janbu_simplified_solve)."""
    return janbu_simplified_solve(sl, tol, max_iter, loads, circle, kh, distributed).F


def janbu_simplified_solve(sl: SliceSet, tol: float = 1e-12, max_iter: int = 500,
                           loads=None, circle=None, kh: float = 0.0,
                           distributed=None) -> Solution:
    """Janbu simplified (:func:`_janbu_simplified_solve`) with the m_alpha
    check (:data:`M_ALPHA_MIN`)."""
    # Passive supports (JANBU_PASSIVE_HORIZONTAL, observed rule, 3 Dec 2026):
    # the full support vector acts on its slice (its vertical part enters the
    # slice's vertical equilibrium and so the base normal) and only its
    # HORIZONTAL component goes to the resisting side of the horizontal force
    # balance.  Slide's solved #048 (seven passive nails, 45-degree plane):
    # Janbu simplified 1.12329; this form 1.12333, the T_N / T_S
    # decomposition 1.14033.  Slide's printed base normals satisfy this
    # balance with F = 1.1233.  Without the flag: the decomposition,
    # F = (resisting + T_N tan(phi) + T_S) / driving.
    if JANBU_PASSIVE_HORIZONTAL and sl.passive:
        pf = _passive_form(sl, loads, circle, force_only=True)
        if pf is not None:
            return _check_m_alpha(_janbu_simplified_solve(pf[0], tol, max_iter, pf[1], circle,
                                                          kh, distributed, passive=pf[2]), pf[0])
    return _check_m_alpha(_janbu_simplified_solve(sl, tol, max_iter, loads, circle, kh,
                                                  distributed), sl)


#: Janbu with passive supports: only the horizontal component of the support
#: force moves to the resisting side (janbu_simplified_solve).  Observed in
#: Slide's solved #048, not documented; adopted by the project owner on
#: 3 Dec 2026.
JANBU_PASSIVE_HORIZONTAL = True


def _janbu_simplified_solve(sl: SliceSet, tol: float = 1e-12, max_iter: int = 500,
                            loads=None, circle=None, kh: float = 0.0,
                            distributed=None, passive=None) -> Solution:
    """Janbu's simplified method (force equilibrium only).
    Solves sum[c'b + (W - u b) tan(phi)] / (cos^2 a * (1 + tan a tan phi / F))
    = F * sum(W * tan a) by fixed-point iteration -- the same construction as
    Bishop's simplified method but with global horizontal force equilibrium
    instead of moment equilibrium.  The interslice shear forces are neglected.
    """
    if sl.envelope is not None:
        fast = _envelope_fast(sl, "janbu_simplified", tol, max_iter, circle, loads, kh,
                              distributed, passive)
        if fast is not None:
            return fast
        return _with_envelope(sl, lambda s_: _check_m_alpha(_janbu_simplified_solve(
            s_, tol, max_iter, loads, circle, kh, distributed, passive), s_))
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld else 0.0)
    q = ld.q_sum if ld is not None else 0.0
    tan_a = sl.sin_a / sl.cos_a
    # c'b = c'l cos(a); the passive support shear projects the same way
    num = sl.c_force * sl.cos_a + (w - sl.pore * sl.b) * sl.tan_phi
    # its cohesive part: the term of a base in tension (no friction; see
    # NO_TENSION_FRICTION): (c'l + N' tan(phi))/cos(a) >= c'b/cos^2(a)
    num_c = sl.c_force * sl.cos_a
    # An external horizontal force contributes to the driving term in proportion
    # to its component along the *sliding* direction, which is slide_sign in the
    # global x axis.  Using ``-q`` unconditionally is correct only for a
    # left-facing slope; on a right-facing one it turns a resisting nail force
    # into a driving one (and collapses the factor of safety of every reinforced
    # wall).  VP2's crack water masked the error because its slope faces left.
    driving = float(np.sum(w * tan_a)) + q * sl.slide_sign
    # passive supports: their horizontal component goes to the resisting side
    # (JANBU_PASSIVE_HORIZONTAL); the vertical part stays in the slice's
    # vertical equilibrium (w above), as for any external force
    Pj = 0.0
    if passive:
        ldp = _loads_by_slice(sl, passive, circle, 0.0, None)
        Pj = ldp.q_sum * sl.slide_sign
    driving -= Pj
    if driving <= 0.0:
        # no failing mass: F is undefined, not infinite
        return Solution.fail(SolveStatus.NO_DRIVING_MASS)
    cos2 = sl.cos_a**2
    f0 = fellenius(sl)
    f = max(f0, 0.5) if np.isfinite(f0) else 1.0
    if _kernels.HAVE_NUMBA and not passive:
        code, fk, itk = _kernels.janbu_iter(
            *(np.ascontiguousarray(v, dtype=np.float64)
              for v in (cos2, tan_a, sl.tan_phi, num, num_c, sl.c_force, sl.pore * sl.dl)),
            float(driving), float(f), float(tol), int(max_iter), float(F_TRIVIAL))
        if code == 0:
            n_fin = ((w - sl.pore * sl.b - sl.c_force * sl.sin_a / fk)
                     / (sl.cos_a + sl.sin_a * sl.tan_phi / fk))
            if float(np.sum(num / (cos2 * (1.0 + tan_a * sl.tan_phi / fk)))) <= 0.0:
                return Solution.fail(SolveStatus.NON_POSITIVE, itk)
            return Solution(fk, SolveStatus.CONVERGED, itk, normals=n_fin)
        return Solution.fail(_ITER_FAIL[code], itk)
    for it in range(1, max_iter + 1):
        denom = cos2 * (1.0 + tan_a * sl.tan_phi / f)
        if np.any(denom <= 1e-9):
            f *= 1.5
            if f > 1e6:
                return Solution.fail(SolveStatus.M_ALPHA, it)
            continue
        # base shear strength floored at zero (STRENGTH_FLOOR)
        f_new = (float(np.sum(np.maximum(num / denom, 0.0))) - Pj) / driving
        if not np.isfinite(f_new) or f_new <= 0.0:
            # a non-positive F is not a factor of safety
            return Solution.fail(SolveStatus.NON_POSITIVE, it)
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            # F = 0 is a trivial fixed point of this iteration (N' -> 0 with F
            # when c' = 0); converging onto it is a collapse, not a solution
            if f_new < F_TRIVIAL:
                return Solution.fail(SolveStatus.TRIVIAL_ROOT, it)
            # vertical equilibrium of the slice without interslice shear
            n_fin = ((w - sl.pore * sl.b - sl.c_force * sl.sin_a / f_new)
                     / (sl.cos_a + sl.sin_a * sl.tan_phi / f_new))
            if float(np.sum(num / denom)) <= 0.0:
                return Solution.fail(SolveStatus.NON_POSITIVE, it)
            return Solution(f_new, SolveStatus.CONVERGED, it, normals=n_fin)
        f = 0.5 * (f + f_new)
    # not converged: never return the last iterate
    return Solution.fail(SolveStatus.NOT_CONVERGED, max_iter)


def janbu_corrected_solve(sl: SliceSet, circle, tol: float = 1e-12, loads=None,
                          kh: float = 0.0, distributed=None,
                          simplified: Solution | None = None) -> Solution:
    """Janbu corrected (f0 * Janbu simplified), with solver status.

    ``simplified``: the Janbu simplified solution of the same slices, loads
    and settings when the caller already has it (it is then not solved a
    second time; identical result)."""
    s = simplified if simplified is not None else janbu_simplified_solve(
        sl, tol=tol, loads=loads, circle=circle, kh=kh, distributed=distributed)
    if not s.ok:
        return s
    f0 = janbu_correction(sl, circle)[0]
    if not np.isfinite(f0):
        return Solution.fail(SolveStatus.INVALID_GEOMETRY, s.iterations)
    return Solution(s.F * f0, SolveStatus.CONVERGED, s.iterations)


def janbu_correction(sl: SliceSet, circle):
    """Janbu's correction factor f0 and the geometry behind it.
    Returns ``(f0, d, L, b1)`` where ``d`` is the greatest perpendicular
    distance of the slip arc from the chord joining its two ground-surface
    intersection points, ``L`` the chord length, and ``b1`` the soil factor
    (0.69 pure-cohesive, 0.31 pure-frictional, otherwise 0.50 including
    multi-material sections, per Slide's documentation).
    f0 = 1 + b1 * (d/L - 1.4 * (d/L)**2)   (Janbu 1973; polynomial fit to
    Janbu's chart as reproduced in Slide's documentation and elsewhere).
    """
    A = np.array([sl.x_left, float(circle.y_lower(np.array([sl.x_left]))[0])])
    B = np.array([sl.x_right, float(circle.y_lower(np.array([sl.x_right]))[0])])
    t = B - A
    L = float(np.linalg.norm(t))
    if L <= 0.0:
        return float("nan"), 0.0, 0.0, float("nan")
    n = np.array([-t[1], t[0]]) / L
    xs = np.linspace(sl.x_left, sl.x_right, 2001)
    P = np.column_stack([xs, circle.y_lower(xs)])
    d = float(np.abs((P - A) @ n).max())
    has_c = bool(np.any(sl.cohesion > 0.0))
    has_phi = bool(np.any(sl.tan_phi > 0.0))
    if sl.envelope is not None:
        # power-curve slices (b1 is documented for c/phi soils only): frictional
        # if a > 0; cohesive if tau(0) = a d^b + c > 0 or if the envelope is
        # curved (b < 1): its tangent at any positive stress has a positive
        # intercept, i.e. a c-phi soil.  Slide's solved #040 (tau = 2
        # sigma^0.7, c = d = 0) uses b1 = 0.50: f0 = 1.07808 for d/L = 0.2306
        # (1 Dec 2026; before, 0.31 was used: Janbu corrected 0.990 against
        # Slide's 1.018 on the same surface).
        env = sl.envelope[np.isfinite(sl.envelope[:, 0])]
        lin = ~np.isfinite(sl.envelope[:, 0])
        tau0 = env[:, 0] * np.power(np.maximum(env[:, 3], 0.0), env[:, 1]) + env[:, 2]
        curved = (env[:, 0] > 0.0) & (env[:, 1] < 1.0)
        has_c = bool(np.any(sl.cohesion[lin] > 0.0) or np.any(tau0 > 0.0) or np.any(curved))
        has_phi = bool(np.any(sl.tan_phi[lin] > 0.0) or np.any(env[:, 0] > 0.0))
    if has_c and not has_phi:
        b1 = 0.69
    elif has_phi and not has_c:
        b1 = 0.31
    else:
        b1 = 0.50
    r = d / L
    f0 = 1.0 + b1 * (r - 1.4 * r * r)
    return float(f0), d, L, b1


def janbu_corrected(sl: SliceSet, circle, tol: float = 1e-12, loads=None, kh: float = 0.0,
                    distributed=None):
    """Janbu corrected FoS; returns ``(F_corrected, f0, d, L)``."""
    f_simpl = janbu_simplified(sl, tol=tol, loads=loads, circle=circle, kh=kh,
                               distributed=distributed)
    f0, d, L, b1 = janbu_correction(sl, circle)
    return f_simpl * f0, f0, d, L


# Morgenstern--Price (Spencer / GLE)
# --------------------------------------------------------------------------
def _mp_slice_arrays(sl: SliceSet, loads=None, circle=None, kh: float = 0.0,
                     distributed=None) -> dict:
    ld = (_loads_by_slice(sl, loads, circle, kh, distributed)
          if (loads or kh or distributed) else None)
    w = sl.weight + (ld.v_add if ld is not None else 0.0)
    return {
        "l": sl.dl,
        "cos_a": sl.cos_a,
        "sin_a": sl.sin_a,
        "W": w,
        "u": sl.pore,
        "c": sl.c_force / sl.dl,   # used only as c*l
        "t": sl.tan_phi,
        # The march below balances horizontal forces as E += S cos a - N sin a
        # + H, i.e. in a frame whose positive axis points AGAINST the sliding
        # direction (sin a is signed by slide_sign).  An external force fx in
        # global +x is therefore H = -slide_sign * fx.  Until 27 Nov 2026 it
        # was passed as +fx: right for left-facing slopes (VP4), wrong in sign
        # on right-facing ones (found by the mirror test).
        "H": (-sl.slide_sign * ld.h_per_slice if ld is not None else np.zeros(sl.n_slices)),
        "m_drive": (ld.m_drive if ld is not None else 0.0),
        # the kernels form sum(W sin_a); the moment equation takes the
        # weight's own arm (SliceSet.drive_sin), the difference is added here
        "w_arm_corr": float(np.sum(w * (sl.drive_sin - sl.sin_a))),
        "W_orig": sl.weight,
        # composite surface: moment arms about the circle centre (general_arms)
        **({"gen": general_arms(sl, circle.xc, circle.yc)}
           if getattr(circle, "general", False) else {}),
    }


def _march_flat_py(arrays, F, lam, f_bounds, want_normals: bool = False):
    """Unpacked march loop; hot path, kept attribute-light.

    Returns ``(moment_residual, E_closure)``, or with ``want_normals`` also the
    list of effective base normal forces ``N'``; ``None`` if a slice base
    degenerates.
    """
    cos_a = arrays["cos_a"].tolist()
    sin_a = arrays["sin_a"].tolist()
    W = arrays["W"].tolist()
    u = arrays["u"].tolist()
    c = arrays["c"].tolist()
    t = arrays["t"].tolist()
    l = arrays["l"].tolist()
    fb = f_bounds.tolist()
    H = arrays["H"].tolist()
    n = len(cos_a)
    N_eff = [0.0] * n
    S = [0.0] * n
    E_prev = 0.0
    X_prev = 0.0
    invF = 1.0 / F
    for i in range(n):
        ca = cos_a[i]
        sa = sin_a[i]
        A = ca + sa * t[i] * invF
        if A <= 1e-9:
            return None
        B = c[i] * l[i] * invF
        ca_l = ca * l[i]
        R0 = W[i] + X_prev - u[i] * ca_l - B * sa
        P = (ca * t[i] * invF - sa) / A
        k = lam * fb[i]
        C = E_prev + B * ca - u[i] * sa * l[i] + P * R0 + H[i]
        den = 1.0 + k * P
        if abs(den) <= 1e-12:
            return None
        X_i = k * C / den
        N_i = (R0 - X_i) / A
        S_i = B + t[i] * N_i * invF
        E_prev = E_prev + S_i * ca - (N_i + u[i] * l[i]) * sa + H[i]
        X_prev = X_i
        N_eff[i] = N_i
        S[i] = S_i
    s_sum = 0.0
    w_sin = 0.0
    for i in range(n):
        s_sum += S[i]
        w_sin += W[i] * sin_a[i]
    m_drive = arrays.get("m_drive", 0.0)
    R = arrays.get("radius", 1.0)
    if want_normals:
        return s_sum - w_sin - m_drive / R - arrays.get("w_arm_corr", 0.0), E_prev, N_eff
    return s_sum - w_sin - m_drive / R - arrays.get("w_arm_corr", 0.0), E_prev


def _kernel_arrays(arrays) -> tuple:
    """Contiguous float64 copies of the slice arrays, cached in ``arrays``."""
    k = arrays.get("_k")
    if k is None:
        k = tuple(np.ascontiguousarray(arrays[n], dtype=np.float64)
                  for n in ("cos_a", "sin_a", "W", "u", "c", "t", "l", "H"))
        arrays["_k"] = k
    return k


def _general_residual(arrays, F, N, S=None):
    """Moment residual about the circle centre on a composite surface, divided
    by R: (sum S r - sum W a - sum (N' + u l) g - M_loads) / R, with
    S = (c l + N' tan phi) / F from the march (``S`` given: the march's own
    base shear, as with the strength floor)."""
    gen = arrays["gen"]
    N = np.asarray(N, dtype=float)
    l = arrays["l"]
    if S is None:
        S = (arrays["c"] * l + arrays["t"] * N) / F
    else:
        S = np.asarray(S, dtype=float)
    m = (float(np.sum(S * gen["r"])) - float(np.sum(arrays["W"] * gen["a"]))
         - float(np.sum((N + arrays["u"] * l) * gen["g"])) - arrays.get("m_drive", 0.0))
    return m / arrays.get("radius", 1.0)


def _march_flat(arrays, F, lam, f_bounds, want_normals: bool = False):
    """Slice march; compiled kernel when numba is available (29 Nov 2026),
    otherwise :func:`_march_flat_py`.  Same operations, same order."""
    if _floor_active(arrays):
        return _march_flat_floor(arrays, F, lam, f_bounds, want_normals)
    if "gen" in arrays:
        out = (_march_flat_py(arrays, F, lam, f_bounds, True) if not _kernels.HAVE_NUMBA
               else _march_flat_kernel(arrays, F, lam, f_bounds))
        if out is None:
            return None
        r = _general_residual(arrays, F, out[2])
        return (r, out[1], list(out[2])) if want_normals else (r, out[1])
    if not _kernels.HAVE_NUMBA:
        return _march_flat_py(arrays, F, lam, f_bounds, want_normals)
    k = _kernel_arrays(arrays)
    fb = np.ascontiguousarray(f_bounds, dtype=np.float64)
    N = np.empty(k[0].shape[0])
    ok, r0, E = _kernels.march(*k, fb, float(F), float(lam), N)
    if not ok:
        return None
    r = r0 - arrays.get("m_drive", 0.0) / arrays.get("radius", 1.0) - arrays.get("w_arm_corr", 0.0)
    if want_normals:
        return r, E, N.tolist()
    return r, E


def _march_flat_kernel(arrays, F, lam, f_bounds):
    k = _kernel_arrays(arrays)
    N = np.empty(k[0].shape[0])
    ok, r0, E = _kernels.march(*k, np.ascontiguousarray(f_bounds, dtype=np.float64),
                               float(F), float(lam), N)
    return (r0, E, N) if ok else None


def _E_vec(arrays, F, lams: np.ndarray, f_bounds) -> np.ndarray:
    """Closing force for many lambda; compiled kernel when numba is available,
    otherwise :func:`_E_vec_py`."""
    if _floor_active(arrays):
        if _kernels.HAVE_NUMBA:
            return _kernels.e_scan_floor(*_kernel_arrays(arrays),
                                         np.ascontiguousarray(f_bounds, dtype=np.float64),
                                         float(F), np.ascontiguousarray(lams, dtype=np.float64))
        vals = [_march_floor_py(arrays, F, float(lm), f_bounds) for lm in np.asarray(lams, float)]
        return np.array([np.nan if v is None else v[1] for v in vals])
    if not _kernels.HAVE_NUMBA:
        return _E_vec_py(arrays, F, lams, f_bounds)
    k = _kernel_arrays(arrays)
    return _kernels.e_scan(*k, np.ascontiguousarray(f_bounds, dtype=np.float64),
                           float(F), np.ascontiguousarray(lams, dtype=np.float64))


def _E_of(arrays, F, lam, f_bounds):
    if _floor_active(arrays):
        out = _march_floor(arrays, F, lam, f_bounds)
        return None if out is None else out[1]
    if _kernels.HAVE_NUMBA:
        ok, E = _kernels.e_one(*_kernel_arrays(arrays),
                               np.ascontiguousarray(f_bounds, dtype=np.float64),
                               float(F), float(lam))
        return E if ok else None
    out = _march_flat(arrays, F, lam, f_bounds)
    return None if out is None else out[1]


def _E_vec_py(arrays, F, lams: np.ndarray, f_bounds) -> np.ndarray:
    """``_E_of`` for many lambda at once: the closing interslice force E.

    The same operations in the same order as :func:`_march_flat`, applied to
    a vector of lambda values, so each element equals the scalar result
    (tested).  NaN marks a degenerate march (the scalar ``None``).
    """
    cos_a = arrays["cos_a"].tolist()
    sin_a = arrays["sin_a"].tolist()
    W = arrays["W"].tolist()
    u = arrays["u"].tolist()
    c = arrays["c"].tolist()
    t = arrays["t"].tolist()
    l = arrays["l"].tolist()
    fb = f_bounds.tolist()
    H = arrays["H"].tolist()
    lams = np.asarray(lams, dtype=float)
    E_prev = np.zeros(lams.shape)
    X_prev = np.zeros(lams.shape)
    bad = np.zeros(lams.shape, dtype=bool)
    invF = 1.0 / F
    for i in range(len(cos_a)):
        ca = cos_a[i]
        sa = sin_a[i]
        A = ca + sa * t[i] * invF
        if A <= 1e-9:
            return np.full(lams.shape, np.nan)
        B = c[i] * l[i] * invF
        ca_l = ca * l[i]
        R0 = W[i] + X_prev - u[i] * ca_l - B * sa
        P = (ca * t[i] * invF - sa) / A
        k = lams * fb[i]
        C = E_prev + B * ca - u[i] * sa * l[i] + P * R0 + H[i]
        den = 1.0 + k * P
        bad |= np.abs(den) <= 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            X_i = k * C / den
        N_i = (R0 - X_i) / A
        S_i = B + t[i] * N_i * invF
        E_prev = E_prev + S_i * ca - (N_i + u[i] * l[i]) * sa + H[i]
        X_prev = X_i
    return np.where(bad, np.nan, E_prev)


#: lambda at a given F always from a scan starting at 0, whatever lambda the
#: previous trial F gave (13 Dec 2026, #085; decided by the project owner).
#: With the warm start, E(lambda) = 0 having several roots, lambda (and so
#: the moment residual) at one F depended on the trial values visited before
#: it: on #085 (active support, non-circular) at F = 1.104 a scan from 0 found
#: no root (it stopped at a pole) while one from +0.5 found lambda = +1.347;
#: whether the F scan saw the sign change into the Spencer/GLE root above it
#: then depended on the order of the trial values, and the surface optimiser
#: found surfaces on which it did (Spencer minima 1.10001, 1.20000, 1.25000
#: with seven seeds).  The scan stops at the first pole on each side of 0
#: (_kernels.LAMBDA_SCAN_CONTINUE off), so lambda(F) is a function of F
#: alone: the root in the pole-free interval around 0, the only interval
#: where every slice's denominator keeps the sign it has at lambda = 0 (the
#: lambda = +1.347 found from +0.5 at F = 1.104 lies beyond a pole, has a
#: negative denominator and is not admissible; its residual made the F scan
#: depend on the order of the trial values).
MP_LAMBDA_FROM_ZERO = True


def _solve_lambda(arrays, F, f_bounds, lam_hint=0.0, lam_max=6.0):
    """Root of the horizontal-closure function E(lambda), preferring |lambda| small.
    E(lambda) is monotone decreasing over its admissible range but carries
    poles where a slice base normal degenerates; a sign change across a pole
    is *not* a root.  We scan outward from ``lam_hint`` (falling back to 0;
    always 0 with :data:`MP_LAMBDA_FROM_ZERO`) in both directions, collect
    the first bracketed sign change of each direction (every one with
    ``_kernels.LAMBDA_SCAN_CONTINUE``, off), bisect the brackets in order of
    increasing |lambda| (poles fail the small-residual test), and return the
    first root whose residual is negligible.
    """
    if MP_LAMBDA_FROM_ZERO:
        lam_hint = 0.0
    # compiled calls below have no strength floor: with the floor active the
    # Python scan runs, its marches dispatched to the floor kernels
    numba_ok = _kernels.HAVE_NUMBA and not _floor_active(arrays)
    if numba_ok:
        # the whole solve in one compiled call (30 Nov 2026; same operations,
        # tests/test_kernels.py); the Python below is the reference
        return float(_kernels.solve_lambda(
            *_kernel_arrays(arrays), np.ascontiguousarray(f_bounds, dtype=np.float64),
            float(F), float(lam_hint), float(lam_max), _w_scale(arrays)))

    def collect_brackets(lam0):
        brackets = []
        e0 = _E_of(arrays, F, lam0, f_bounds)
        if e0 is None:
            return brackets, None
        for direction in (1.0, -1.0):
            if numba_ok:
                # compiled scan: same sequence, same rule (29 Nov 2026)
                found_k, a_k, b_k = _kernels.bracket_scan(
                    *_kernel_arrays(arrays), np.ascontiguousarray(f_bounds, dtype=np.float64),
                    float(F), float(lam0), float(e0), direction, float(lam_max))
                if found_k:
                    brackets.append((a_k, b_k))
                continue
            # the same lambda sequence as a scalar scan (repeated addition),
            # evaluated in vectorised chunks; identical values, far fewer
            # Python-level marches.  The scan still stops at the first sign
            # change, exactly as before.
            seq = []
            lam = lam0 + direction * 0.05
            while abs(lam) <= lam_max:
                seq.append(lam)
                lam += direction * 0.05
            prev_lam, prev_val = lam0, e0
            found = False
            # first steps scalar (the root is usually near the hint), the rest
            # of the direction in one vectorised call
            chunks = [seq[:4], seq[4:]]
            for chunk in chunks:
                if not chunk:
                    continue
                if len(chunk) <= 4:
                    vals = [(_E_of(arrays, F, lm, f_bounds)) for lm in chunk]
                    vals = [float("nan") if v is None else v for v in vals]
                else:
                    vals = _E_vec(arrays, F, np.array(chunk), f_bounds).tolist()
                for lam, val in zip(chunk, vals):
                    if val == val:                       # not NaN (degenerate)
                        if prev_val * val <= 0.0:
                            a, b = (prev_lam, lam) if prev_lam < lam else (lam, prev_lam)
                            brackets.append((a, b))
                            if not _kernels.LAMBDA_SCAN_CONTINUE:
                                found = True
                                break  # nearest bracket in this direction is enough
                            # (13 Dec 2026) every bracket of the direction: one
                            # that is a pole must not hide a root beyond it
                        prev_lam, prev_val = lam, val
                if found:
                    break
        return brackets, e0
    # candidates: brackets from the warm-start centre first, then from 0
    cand = []
    b1, e_start = collect_brackets(lam_hint)
    cand.extend(b1)
    if lam_hint != 0.0:
        b2, _ = collect_brackets(0.0)
        cand.extend(b2)
    elif not cand:
        pass
    # if the warm start yielded nothing at all, try 0 (already covered) - kept as written
    scale = _w_scale(arrays)
    def bisect(a, b):
        if numba_ok:
            # compiled: the same Brent iteration (SciPy's algorithm) and the
            # same bisection fallback (29 Nov 2026; tests/test_kernels.py)
            code, root_k, res_k = _kernels.lambda_root(
                *_kernel_arrays(arrays), np.ascontiguousarray(f_bounds, dtype=np.float64),
                float(F), float(a), float(b), 4 * np.finfo(float).eps)
            if code == 0:
                return None, None
            return root_k, (res_k if code == 1 else None)
        fa = _E_of(arrays, F, a, f_bounds)
        if fa is None:
            return None, None
        # Brent's method on the same bracket finds the same root to 1e-12 in
        # ~10 marches instead of ~45; plain bisection stays as the fallback
        # (a pole or a degenerate march inside the bracket).  The pole check
        # on the residual below is unchanged.
        fb_ = _E_of(arrays, F, b, f_bounds)
        if fb_ is not None and fa * fb_ <= 0.0:
            def e_or_raise(lmb):
                v = _E_of(arrays, F, lmb, f_bounds)
                if v is None:
                    raise ValueError("degenerate march")
                return v
            try:
                root = brentq(e_or_raise, a, b, xtol=1e-12, rtol=4 * np.finfo(float).eps,
                              maxiter=100)
                return root, _E_of(arrays, F, root, f_bounds)
            except (ValueError, RuntimeError):
                pass
        for _ in range(60):
            mid = 0.5 * (a + b)
            fm = _E_of(arrays, F, mid, f_bounds)
            if fm is None:
                # land exactly on a pole: nudge and fail this bracket
                return None, None
            if fa * fm <= 0.0:
                b = mid
            else:
                a, fa = mid, fm
            if abs(b - a) < 1e-12:
                break
        root = 0.5 * (a + b)
        return root, _E_of(arrays, F, root, f_bounds)
    seen = set()
    for a, b in sorted(cand, key=lambda p: abs(0.5 * (p[0] + p[1]))):
        key = (round(a, 9), round(b, 9))
        if key in seen:
            continue
        seen.add(key)
        root, res = bisect(a, b)
        if root is not None and res is not None and abs(res) < 1e-6 * scale:
            return root
    return float("nan")


def _w_scale(arrays) -> float:
    """max(1, |sum W|), the residual scale of _solve_lambda (cached)."""
    sc = arrays.get("_wscale")
    if sc is None:
        sc = max(1.0, abs(arrays["W"].sum()))
        arrays["_wscale"] = sc
    return sc


def _moment_at(arrays, F: float, f_slice: np.ndarray, lam_hint: float = 0.0) -> tuple[float, float]:
    if MP_LAMBDA_FROM_ZERO:
        lam_hint = 0.0
    if _kernels.HAVE_NUMBA and "gen" in arrays and not _floor_active(arrays):
        k = _kernel_arrays(arrays)
        gk = arrays.get("_gk")
        if gk is None:
            gk = tuple(np.ascontiguousarray(arrays["gen"][n_], dtype=np.float64)
                       for n_ in ("r", "a", "g"))
            arrays["_gk"] = gk
        lam, ok, r = _kernels.moment_at_general(
            *k, np.ascontiguousarray(f_slice, dtype=np.float64), float(F), float(lam_hint),
            6.0, _w_scale(arrays), *gk, float(arrays.get("m_drive", 0.0)),
            float(arrays.get("radius", 1.0)), np.empty(k[0].shape[0]))
        if not np.isfinite(lam) or not ok:
            return float("nan"), float(lam)
        return float(r), float(lam)
    if _kernels.HAVE_NUMBA and "gen" not in arrays and not _floor_active(arrays):
        # lambda and the moment residual in one compiled call (30 Nov 2026)
        k = _kernel_arrays(arrays)
        lam, ok, r0 = _kernels.moment_at(
            *k, np.ascontiguousarray(f_slice, dtype=np.float64), float(F), float(lam_hint),
            6.0, _w_scale(arrays), np.empty(k[0].shape[0]))
        if not np.isfinite(lam) or not ok:
            return float("nan"), float(lam)
        return (r0 - arrays.get("m_drive", 0.0) / arrays.get("radius", 1.0)
                - arrays.get("w_arm_corr", 0.0)), float(lam)
    lam = _solve_lambda(arrays, F, f_slice, lam_hint=lam_hint)
    if not np.isfinite(lam):
        return float("nan"), lam
    out = _march_flat(arrays, F, lam, f_slice)
    if out is None:
        return float("nan"), lam
    return out[0], lam


# ---------------------------------------------------------------------------
# Morgenstern--Price (Spencer, GLE) with the base shear strength floored at
# zero (MP_STRENGTH_FLOOR; 22 Dec 2026, GitHub issue #1)
# ---------------------------------------------------------------------------
#: Spencer / GLE: a slice base whose shear strength c l + N' tan(phi) would be
#: negative carries no base shear (as STRENGTH_FLOOR in Bishop, Janbu and
#: Ordinary).  OBSERVED in Slide (owner's Spencer slice query of Slide's
#: surface #3364 of #091-2, 22 Dec 2026): on the two crest slices, whose bases
#: are in tension (N' = -56.73 and -5.42 kN), Slide's base shear is exactly
#: zero; brink's march with the floor reproduces all 25 slices at Slide's
#: F = 0.98127 and lambda (slices 1-23 within 0.4%, the two tension slices
#: -57.5 and -4.7 kN).  The floor makes E(lambda) piecewise smooth and can
#: create roots that the march without it does not have (on #3364 a second
#: Spencer root, F = 0.981 with lambda = +0.057, next to F = 1.154 with
#: lambda = -0.195; without the floor brink's only root is 1.164), born at a
#: fold of the curve E(F, lambda) = 0 that the lambda-nearest-zero scan of
#: the moment residual cannot follow.  With the floor the roots are therefore
#: found by following every branch of E = 0 (_mp_branch_roots).
#: "circles" (default since 29 Dec 2026, decided by the project owner): on
#: plain circles only and only to correct the root found without the floor
#: (MP_FLOOR_FOLLOW_LAM): no branch search.  True: on every surface, with the
#: branch search; on the non-circular walls the floor hinges on borderline
#: tension on single slices (report, section on the strength floor) and stays
#: off there.  False: never.
#: Why no branch search on circles: OBSERVED on random circles of Slide's
#: solved files, Slide rejects all 66 Spencer roots that only that search
#: finds on #058, #059, #087-1, #092-1 and #094-1 (code -111); on #038-1 and
#: #038-2 such roots lay 3% below Bishop on the same circle, on #092-1 one of
#: 0.703 replaced 1.258.
MP_STRENGTH_FLOOR: bool | str = "circles"
#: Largest change of lambda between the root without the floor and the same
#: root with it (MP_STRENGTH_FLOOR = "circles").  MEASURED: at most 0.007 on
#: 1,009 roots of #012 (median error against Slide 0.80% -> 0.14%); jumps to
#: other roots change it by 0.3 to 3.3 (#059, #092-1).
MP_FLOOR_FOLLOW_LAM = 0.05
#: set while force_inclination_solve runs with FORCE_STRENGTH_FLOOR
_FLOOR_FORCED = [False]


def _floor_active(arrays) -> bool:
    """True where the march applies the strength floor: ``arrays["floor"]``,
    set by _mp_solve and kept with the solution (``mp_state``), so that the
    thrust line and the convergence curves use the equations of the root."""
    return bool(arrays.get("floor", False)) or _FLOOR_FORCED[0]


#: lambda range and step of the branch search (_mp_branch_roots); F values:
#: MP_BRANCH_F_POINTS between 0.5 and 2 times the seed (as the scan grid)
MP_BRANCH_LAM_MAX = 6.0         # as the scan of _solve_lambda
MP_BRANCH_LAM_STEP = 0.05        # as the scan of _solve_lambda
MP_BRANCH_F_POINTS = 41
#: largest lambda difference of two linked roots when the root counts of
#: neighbouring F values differ
MP_BRANCH_LINK = 1.0


def _march_floor_py(arrays, F, lam, f_bounds):
    """The slice march with the strength floor (Python reference of
    _kernels.march_floor, same operations): ``(sum S - sum W sin a, E, N', S)``
    or None where a slice degenerates."""
    ca_, sa_, W_, u_, c_, t_, l_, H_ = (arrays[k] for k in
                                        ("cos_a", "sin_a", "W", "u", "c", "t", "l", "H"))
    n = ca_.size
    N_out = np.empty(n)
    S_out = np.empty(n)
    E_prev = 0.0
    X_prev = 0.0
    invF = 1.0 / F
    for i in range(n):
        ca, sa = float(ca_[i]), float(sa_[i])
        if ca + sa * float(t_[i]) * invF <= 1e-9:
            return None
        for floored in (0, 1):
            ti = float(t_[i]) if floored == 0 else 0.0
            ci = float(c_[i]) if floored == 0 else 0.0
            A = ca + sa * ti * invF
            B = ci * float(l_[i]) * invF
            R0 = float(W_[i]) + X_prev - float(u_[i]) * ca * float(l_[i]) - B * sa
            P = (ca * ti * invF - sa) / A
            k = lam * float(f_bounds[i])
            C = E_prev + B * ca - float(u_[i]) * sa * float(l_[i]) + P * R0 + float(H_[i])
            den = 1.0 + k * P
            if abs(den) <= 1e-12:
                return None
            X_i = k * C / den
            N_i = (R0 - X_i) / A
            S_i = B + ti * N_i * invF
            if floored == 1 or float(c_[i]) * float(l_[i]) + float(t_[i]) * N_i >= 0.0:
                break
        E_prev = E_prev + S_i * ca - (N_i + float(u_[i]) * float(l_[i])) * sa + float(H_[i])
        X_prev = X_i
        N_out[i] = N_i
        S_out[i] = S_i
    s_sum = 0.0
    w_sin = 0.0
    for i in range(n):
        s_sum += S_out[i]
        w_sin += float(W_[i]) * float(sa_[i])
    return s_sum - w_sin, E_prev, N_out, S_out


def _march_floor(arrays, F, lam, f_bounds):
    """(r0, E, N', S) of the march with the strength floor, or None."""
    if not _kernels.HAVE_NUMBA:
        return _march_floor_py(arrays, F, lam, f_bounds)
    k = _kernel_arrays(arrays)
    N = np.empty(k[0].shape[0])
    S = np.empty(k[0].shape[0])
    ok, r0, E = _kernels.march_floor(*k, np.ascontiguousarray(f_bounds, dtype=np.float64),
                                     float(F), float(lam), N, S)
    return (r0, E, N, S) if ok else None


def _march_flat_floor(arrays, F, lam, f_bounds, want_normals=False):
    """_march_flat with the strength floor: (moment residual, E[, N'])."""
    out = _march_floor(arrays, F, lam, f_bounds)
    if out is None:
        return None
    r0, E, N, S = out
    if "gen" in arrays:
        r = _general_residual(arrays, F, N, S)
    else:
        r = r0 - arrays.get("m_drive", 0.0) / arrays.get("radius", 1.0) - arrays.get("w_arm_corr", 0.0)
    return (r, E, list(N)) if want_normals else (r, E)


def _lam_root_floor(arrays, F, f_slice, a, b, scale):
    """lambda root of E(F, .) in [a, b] (a bracket), or None if the sign
    change is a pole or a jump of the floor rather than a root."""
    if _kernels.HAVE_NUMBA and _floor_active(arrays):
        # the same Brent iteration, compiled (29 Dec 2026; the search spent
        # nearly all its time here; tests/test_mp_floor.py)
        ok, r, res = _kernels.lambda_root_floor(
            *_kernel_arrays(arrays), np.ascontiguousarray(f_slice, dtype=np.float64),
            float(F), float(a), float(b), 1e-13, 4 * np.finfo(float).eps, 200)
        return float(r) if ok and abs(res) < 1e-6 * scale else None

    def e(lm):
        v = _E_of(arrays, F, lm, f_slice)
        if v is None:
            raise ValueError("degenerate march")
        return v
    try:
        r = brentq(e, a, b, xtol=1e-13, rtol=4 * np.finfo(float).eps, maxiter=200)
        res = e(r)
    except (ValueError, RuntimeError):
        return None
    return float(r) if abs(res) < 1e-6 * scale else None


#: points of the floor-aware moment scan around a root with a tension slice
MP_FLOOR_SCAN_POINTS = 61


def _mp_floor_scan(arrays, f_slice, F_lo, F_hi) -> list[tuple[float, float]]:
    """(F, lambda) roots of the moment residual with the strength floor in
    [F_lo, F_hi] (MP_FLOOR_SCAN_POINTS values; lambda nearest zero at each F,
    as the scan of morgenstern_price_solve; sign changes refined by Brent).
    Used around a root of the scan without the floor that has a tension
    slice (MP_STRENGTH_FLOOR)."""
    out = []
    Fs = np.linspace(F_lo, F_hi, MP_FLOOR_SCAN_POINTS)
    vals = [_moment_at(arrays, float(F), f_slice)[0] for F in Fs]

    def r_or_raise(F_):
        v = _moment_at(arrays, float(F_), f_slice)[0]
        if not np.isfinite(v):
            raise ValueError("non-finite residual")
        return v
    for a, b, ra, rb in zip(Fs[:-1], Fs[1:], vals[:-1], vals[1:]):
        if not (np.isfinite(ra) and np.isfinite(rb)) or ra * rb > 0.0:
            continue
        try:
            root = brentq(r_or_raise, float(a), float(b), xtol=1e-12,
                          rtol=4 * np.finfo(float).eps, maxiter=100)
        except (ValueError, RuntimeError):
            continue
        lam = _solve_lambda(arrays, root, f_slice)
        if np.isfinite(lam):
            out.append((float(root), float(lam)))
    return out


def _mp_branch_roots(arrays, f_slice, grid) -> list[tuple[float, float]]:
    """All (F, lambda) with E = 0 and moment residual 0 found by following
    the branches of E(F, lambda) = 0 over the F values ``grid`` and lambda in
    +-MP_BRANCH_LAM_MAX (MP_STRENGTH_FLOOR).  At each F every lambda root is
    found (sign changes of E on a lambda grid, refined, poles and jumps
    rejected) with its moment residual M.  Roots of neighbouring F values are
    linked into branches (nearest lambda, one to one); a sign change of M
    along a branch is refined by Brent in F with lambda followed locally.
    Two roots that appear (or vanish) together between neighbouring F values
    lie on one curve through a fold; a sign change of M between them is
    refined by Brent in lambda along that curve, F(lambda) from E = 0 between
    the two F values."""
    scale = _w_scale(arrays)
    lams = np.arange(-MP_BRANCH_LAM_MAX, MP_BRANCH_LAM_MAX + 0.5 * MP_BRANCH_LAM_STEP,
                     MP_BRANCH_LAM_STEP)

    def M_at(F, lm):
        o = _march_flat_floor(arrays, F, lm, f_slice)
        return float("nan") if o is None else float(o[0])

    cols = []
    for F in grid:
        F = float(F)
        E = np.asarray(_E_vec(arrays, F, lams, f_slice), dtype=float)
        roots = []
        fin = np.isfinite(E)
        with np.errstate(invalid="ignore"):
            change = fin[:-1] & fin[1:] & ~(E[:-1] * E[1:] > 0.0)
        for j in np.nonzero(change)[0].tolist():
            lr = _lam_root_floor(arrays, F, f_slice, float(lams[j]), float(lams[j + 1]), scale)
            if lr is not None:
                m = M_at(F, lr)
                if np.isfinite(m):
                    roots.append((lr, m))
        cols.append((F, roots))

    def lam_near(F, lm0, w0):
        """the root of E(F, .) nearest lm0, searched in widening windows"""
        w = w0
        for _ in range(6):
            a, b = lm0 - w, lm0 + w
            xs = np.linspace(a, b, 9)
            es = np.asarray(_E_vec(arrays, F, xs, f_slice), dtype=float)
            best = None
            for j in range(8):
                if np.isfinite(es[j]) and np.isfinite(es[j + 1]) and es[j] * es[j + 1] <= 0.0:
                    r = _lam_root_floor(arrays, F, f_slice, float(xs[j]), float(xs[j + 1]), scale)
                    if r is not None and (best is None or abs(r - lm0) < abs(best - lm0)):
                        best = r
            if best is not None:
                return best
            w *= 2.0
        return None

    out = []
    for (Fa, ra), (Fb, rb) in zip(cols[:-1], cols[1:]):
        # link roots one to one: in lambda order when both F values have the
        # same number of roots (lambda can move fast with F: -10 per unit F
        # on #087-2 #5006, 0.4 between grid values), otherwise by nearest
        # lambda within MP_BRANCH_LINK
        used_a, used_b, links = set(), set(), []
        if len(ra) == len(rb):
            for i, (x, y) in enumerate(zip(sorted(ra), sorted(rb))):
                used_a.add(ra.index(x))
                used_b.add(rb.index(y))
                links.append((x, y))
        else:
            pairs = sorted(((abs(x[0] - y[0]), i, j) for i, x in enumerate(ra)
                            for j, y in enumerate(rb)))
            for d, i, j in pairs:
                if i in used_a or j in used_b or d > MP_BRANCH_LINK:
                    continue
                used_a.add(i)
                used_b.add(j)
                links.append((ra[i], rb[j]))
        for (la, ma), (lb, mb) in links:
            if ma * mb > 0.0:
                continue
            state = {"lam": la}

            def g(F_):
                lp = state["lam"]
                lm = lam_near(F_, lp, max(0.01, abs(lb - la)))
                if lm is None:
                    raise ValueError("branch lost")
                state["lam"] = lm
                return M_at(F_, lm)
            try:
                Fr = brentq(g, Fa, Fb, xtol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)
                lr = lam_near(Fr, state["lam"], 0.005)
            except (ValueError, RuntimeError):
                continue
            if lr is not None:
                out.append((float(Fr), float(lr)))
        # roots appearing or vanishing in pairs (a fold between Fa and Fb)
        for roots, used, F_in, F_out in ((rb, used_b, Fb, Fa), (ra, used_a, Fa, Fb)):
            free = sorted(r for k_, r in enumerate(roots) if k_ not in used)
            for (l1, m1), (l2, m2) in zip(free[:-1], free[1:]):
                if m1 * m2 > 0.0:
                    continue

                def F_of(lm):
                    e_in = _E_of(arrays, F_in, lm, f_slice)
                    e_out = _E_of(arrays, F_out, lm, f_slice)
                    if e_in is None or e_out is None or e_in * e_out > 0.0:
                        return None
                    try:
                        return brentq(lambda F_: _E_of(arrays, F_, lm, f_slice) or 0.0,
                                      min(F_in, F_out), max(F_in, F_out), xtol=1e-13,
                                      rtol=4 * np.finfo(float).eps, maxiter=200)
                    except (ValueError, RuntimeError):
                        return None

                def h(lm):
                    if abs(lm - l1) < 1e-12:
                        return m1
                    if abs(lm - l2) < 1e-12:
                        return m2
                    F_ = F_of(lm)
                    if F_ is None:
                        raise ValueError("no fold curve")
                    return M_at(F_, lm)
                try:
                    lr = brentq(h, l1, l2, xtol=1e-12, rtol=4 * np.finfo(float).eps, maxiter=100)
                    Fr = F_of(lr)
                except (ValueError, RuntimeError):
                    continue
                if Fr is not None:
                    lr2 = lam_near(Fr, lr, 0.005)
                    if lr2 is not None:
                        out.append((float(Fr), float(lr2)))
    uniq = []
    for F_, l_ in out:
        if not any(abs(F_ - a) < 1e-7 and abs(l_ - b) < 1e-6 for a, b in uniq):
            uniq.append((F_, l_))
    return uniq


def morgenstern_price(sl: SliceSet, f_kind: str = "constant", tol: float = 1e-10,
                      max_iter: int = 60, f_seed: float | None = None, loads=None,
                      circle=None, kh: float = 0.0, distributed=None) -> float:
    """Morgenstern--Price F; ``nan`` if not admissible (see morgenstern_price_solve)."""
    return morgenstern_price_solve(sl, f_kind, tol, max_iter, f_seed, loads,
                                   circle, kh, distributed).F


#: "x": half-sine of the normalised x of the slice boundaries (default);
#: "index": of the boundary index (the behaviour until 29 Nov 2026)
INTERSLICE_X = "x"

#: Smallest admissible base-normal denominator D in a Morgenstern--Price
#: solution (Whitman & Bailey 1967 m_alpha limit, applied to D).
MP_D_MIN = 0.2
#: Plain circles only (29 Dec 2026, decided by the project owner): a root with
#: D below MP_D_MIN is also accepted when the published quantity itself,
#: m_alpha = cos a + sin a tan(phi)/F, is at least MP_D_MIN on every slice, at
#: the root and at the Janbu simplified F, and min D >= MP_D_RATIO min m_alpha.
#: Why: #012's critical circle has D = 0.198 only because m_alpha = 0.214 is
#: itself near the limit (lambda = -0.014); brink rejected the root and
#: reported 1.0937 (published 1.079).  On about 1,800 of Slide's circles with
#: a Spencer F none has m_alpha < 0.2, 24 have D < 0.2.  Without the ratio
#: spurious roots return: #015 0.2635 (published 0.409) with m_alpha = 0.78
#: and D = 0.016, i.e. a steep interslice force (lambda = 1.09) that cancels a
#: sound m_alpha.  The value 0.5 is brink's choice from #011, #012, #013 and
#: #015, not a published limit.  None: the rule is off (D >= MP_D_MIN only).
MP_D_RATIO: float | None = 0.5

#: Interslice strength check of Morgenstern--Price roots (3 Dec 2026; option
#: (b) of the project owner, OFF by default -- see below).  On every interior
#: slice boundary the interslice
#: shear X must not exceed the shear strength of the vertical boundary
#: mobilised at the same F:
#:     |X| <= (C + max(E - U, 0) tan(phi)_avg) / F,
#: with C = integral of c over the boundary height, tan(phi)_avg its
#: height-average, U the pore-water force on the boundary and E the
#: interslice normal force (compression positive).  Morgenstern & Price
#: (1965) and Duncan & Wright (Soil Strength and Slope Stability) list this
#: among the acceptability conditions of a solution.  Found necessary on
#: strongly concave optimised surfaces (#015, #083 profile-II, #085 active):
#: roots there need 2.5-8 times the interslice shear of the other solutions
#: and violate it on 21-62 % of the boundaries; every other solution on the
#: same models satisfies it with a margin of 1.47 or more.
#: OFF.  With MP_INTERSLICE_MIN_RATIO a root would be rejected when the
#: smallest ratio of mobilised boundary strength to interslice shear falls
#: below that value.  Tried on 14 Dec 2026 with 0.5 and withdrawn the same
#: day: 33 of the 120 critical non-circular Spencer/GLE solutions of the
#: verification batch have a ratio below 0.5, most 0.00, among them results
#: that match the published values (#086 high Spencer 1.573 / 1.594, #092-2
#: GLE 1.131 / 1.132, #089-2, the reinforced walls #087-2 to #094-2;
#: cohesionless boundaries with tensile E, or reinforcement).  The ratio does
#: not separate spurious from published solutions.  The strict form (ratio 1) would reject the
#: published ACADS 1(a) / VP #1 GLE solution (0.986, as published), which
#: violates it by about 6 % on 11 boundaries in the compressed middle of the
#: mass (lambda = -0.525 with the half-sine function: X/E about 0.53 against
#: about 0.50 available).  Why it is needed: with lambda independent of the
#: scan order (MP_LAMBDA_FROM_ZERO) the non-circular optimiser reached
#: Spencer roots that the old solver had failed to converge on, e.g. #072
#: case 2a/2b: 0.855 / 0.906 (published 1.382 / 1.632, the old code 1.405 /
#: 1.162) with lambda 1.61 / 5.33, ratio 0.00 on 9 of 9 boundaries and a
#: tensile base force of -3e4 kN/m; but see above.  The diagnostic below
#: still reports every ratio under 1.
MP_INTERSLICE_STRENGTH = False
MP_INTERSLICE_MIN_RATIO = 1.0

#: Largest admitted |lambda| of a Morgenstern--Price (Spencer, GLE) root.
#: Default None (no limit), decided 15 Dec 2026 after a full batch with 1.0.
#: A root with |lambda| above it is rejected (status MP_LAMBDA_RANGE); the
#: solver's other roots stay eligible.  The interslice functions are
#: normalised to a peak of 1, so |lambda| is the tangent of the steepest
#: interslice inclination: 1.0 admits inclinations up to 45 deg.
#: Why no limit: critical solutions that match the published values have
#: |lambda| well above 1, mostly circles with reinforcement: #090-1 Spencer /
#: GLE -1.81 / -3.09 (1.0003 / 1.0010 vs 1.002 / 1.004), #089-2 -1.28 /
#: -1.58, #093-2 Spencer -1.26, #085 circle GLE -1.40, #043-circ -5.88 /
#: -5.76, #087-1 and #094-1 -1.6 to -3.2.  The batch with 1.0 turned six
#: verdicts from pass to flag and lost #043-circ; 1.25 would also reject
#: #090-1, #089-2 and #093-2.  The admissibility of steep roots (#072 below)
#: stays open (issue #5).  Other programs: SLOPE/W searches lambda
#: in -1.25 to +1.25 by default ("Stability Modeling with SLOPE/W", Oct 2022,
#: p. 39: "SLOPE/W by default uses lambda values that varying from -1.25 to
#: +1.25"; GEO Report 208, Hong Kong 2006: near +-1.25 "the inter-slice
#: forces are steeply inclined to the horizontal"); Slide2 has an optional
#: min/max lambda (off in all 250 Rocscience verification models); XSLOPE
#: brackets Morgenstern--Price in [-1.5, 1.5].  1.0 is stricter than all of
#: them; it is a chosen limit, not a property of the method.
#: Background: with lambda independent of the scan order (MP_LAMBDA_FROM_ZERO) the
#: optimiser reached #072 case 2a/2b Spencer roots with lambda 1.61 / 5.33,
#: 0.855 / 0.906 against the published 1.382 / 1.632.  Among the 82
#: non-circular critical solutions with a published value, every one within a
#: few per cent of it has |lambda| <= 0.75; the five with |lambda| > 1 are
#: 10-45% below it (#015, #072 2a/2b and #074 Spencer, #085 GLE).  That check
#: covered only non-circular minima, hence the limit failed on circles.
MP_LAMBDA_MAX: float | None = None
#: Gauss-Legendre points per boundary for the strength integrals
_SIDE_GAUSS = np.polynomial.legendre.leggauss(8)


def _side_strength(sl: "SliceSet"):
    """(h, C, tan_phi_avg, U) on the interior slice boundaries of ``sl``, or
    None.  C = int c dz, U = int max(u, 0) dz over the boundary height."""
    if sl.sides is None:
        return None
    ground, xb, yb = sl.sides
    if xb.size == 0:
        return None
    yt = ground.y_top(xb)
    h = np.maximum(yt - yb, 0.0)
    g, w = _SIDE_GAUSS
    zs = yb[:, None] + 0.5 * h[:, None] * (g[None, :] + 1.0)
    X = np.repeat(xb[:, None], g.size, axis=1)
    try:
        c, t = ground.strength_at(X.ravel(), zs.ravel())
        u = ground.pore_pressure_at(X.ravel(), zs.ravel())
    except ValueError:
        return None
    c, t, u = (np.asarray(a, float).reshape(zs.shape) for a in (c, t, u))
    u = np.where(np.isfinite(u), np.maximum(u, 0.0), 0.0)
    half = 0.5 * h
    C = half * (c * w).sum(axis=1)
    T = 0.5 * (t * w).sum(axis=1)              # average of tan(phi) over the height
    U = half * (u * w).sum(axis=1)
    return h, C, T, U


def _march_EX(arrays, F, lam, f_bounds):
    """Interslice forces (E, X) on every boundary at (F, lambda), the march of
    :func:`_march_flat_py` keeping them (in the march frame)."""
    ca, sa, W, u, c, t, l, H = (np.asarray(arrays[k], float)
                                for k in ("cos_a", "sin_a", "W", "u", "c", "t", "l", "H"))
    fb = np.asarray(f_bounds, float)
    n = ca.size
    E = np.zeros(n + 1)
    X = np.zeros(n + 1)
    invF = 1.0 / F
    floor = _floor_active(arrays)
    for i in range(n):
        # with the strength floor a slice whose strength comes out negative is
        # solved again without base strength (as _march_floor_py)
        for ci, ti in ((c[i], t[i]), (0.0, 0.0)):
            A = ca[i] + sa[i] * ti * invF
            B = ci * l[i] * invF
            R0 = W[i] + X[i] - u[i] * ca[i] * l[i] - B * sa[i]
            P = (ca[i] * ti * invF - sa[i]) / A
            k = lam * fb[i]
            C = E[i] + B * ca[i] - u[i] * sa[i] * l[i] + P * R0 + H[i]
            X[i + 1] = k * C / (1.0 + k * P)
            N = (R0 - X[i + 1]) / A
            S = B + ti * N * invF
            if not floor or c[i] * l[i] + t[i] * N >= 0.0:
                break
        E[i + 1] = E[i] + S * ca[i] - (N + u[i] * l[i]) * sa[i] + H[i]
    return E, X


#: Report the interslice strength margin of every accepted Morgenstern--Price
#: root as a warning when it is below 1 (3 Dec 2026, option (d) of the
#: project owner): nothing is rejected, the user sees how far the root's
#: interslice shear exceeds the boundary strength.
MP_INTERSLICE_DIAGNOSTIC = True


def interslice_margin(sl: "SliceSet", arrays, F, lam, f_slice):
    """(smallest ratio of mobilised boundary strength to interslice shear,
    number of boundaries with ratio < 1, number of interior boundaries), or
    None when the boundary data are unavailable.  See
    :data:`MP_INTERSLICE_STRENGTH` for the strength."""
    side = _side_strength(sl)
    if side is None or side[0].size != arrays["cos_a"].size - 1:
        return None
    h, C, T, U = side
    E, X = _march_EX(arrays, F, lam, f_slice)
    Ei, Xi = E[1:-1], X[1:-1]
    # the march frame's positive axis points against sliding; a compressive
    # interslice force is then -slide_sign * E (checked on #015 and #083)
    Ec = -sl.slide_sign * Ei
    avail = (C + np.maximum(Ec - U, 0.0) * T) / F
    tol = 1e-9 * max(1.0, float(np.sum(np.abs(arrays["W"]))))
    absX = np.abs(Xi)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(absX > tol, (avail + tol) / np.maximum(absX, tol), np.inf)
    return float(np.min(ratio)) if ratio.size else np.inf, int(np.sum(ratio < 1.0)), int(ratio.size)


def thrust_line(sl: "SliceSet", sol: "Solution", loads=None, circle=None,
                kh: float = 0.0, distributed=None) -> dict | None:
    """Line of thrust of a Morgenstern--Price (Spencer/GLE) solution
    (diagnostic; 16 Dec 2026, GitHub issue #5).  Nothing is rejected here.

    The interslice forces (E, X) of the solution are known on every slice
    boundary; where the normal force E acts follows from the moment
    equilibrium of each slice, marched from the left end (Spencer 1967,
    1973; Morgenstern & Price 1965).  The slice forces act where the solvers'
    moment equation puts them: the weight (with the vertical loads) on the
    slice centreline, the base forces through the base point (the chord
    midpoint; on a plain circle the point of the arc whose normal is the
    chord's, since the base shear has the arm R and the normal passes
    through the centre), horizontal
    loads at their own elevation, point loads' vertical parts at their own x
    where the solvers take that arm (plain circles).  Moments are counter-
    clockwise in the global frame about each slice's base point.

    Returns ``x`` (the n + 1 boundaries), ``y_slip`` and ``y_ground`` there,
    ``E`` (interslice normal force, positive in compression, kN/m), ``X``
    (shear, kN/m), ``y_thrust`` (NaN at the two ends and wherever E is
    negligible) and ``closure``: the moment left over at the right end
    divided by sum|W| times the mass height, which is zero when the per-slice
    balances agree with the global moment equation the root satisfies (a
    check of this function, not of the root).  None without ``sol.mp_state``.
    """
    if sol is None or sol.mp_state is None:
        return None
    arrays, f_slice, lam = sol.mp_state
    E, X = _march_EX(arrays, sol.F, lam, f_slice)
    s = sl.slide_sign
    Gx = -s * E                 # force on the slice right of a boundary from its left
    Gy = -X                     # neighbour; positive Gx = compression
    n = sl.n_slices
    xb = sl.x_left + np.concatenate([[0.0], np.cumsum(sl.b)])
    xm, yb = sl.x_mid, sl.y_base
    plain_circle = (circle is not None and hasattr(circle, "R") and hasattr(circle, "xc")
                    and not getattr(circle, "general", False)
                    and not getattr(circle, "composite", False))
    px, py = xm.astype(float).copy(), yb.astype(float).copy()
    if plain_circle:
        # the base shear acts along the chord at the distance R from the
        # centre and the base normal through the centre: both pass through
        # the point where the circle's normal is the chord's normal
        nx, ny = s * sl.sin_a, sl.cos_a          # normal into the mass
        px, py = circle.xc - circle.R * nx, circle.yc - circle.R * ny
    W = np.asarray(arrays["W"], float)
    m_ext = -(xm - px) * W      # weight and vertical loads on the centreline
    if kh and sl.y_centroid is not None:
        fx = s * kh * sl.weight
        m_ext -= (sl.y_centroid - py) * fx
    edges = xb
    if distributed:
        for dl in distributed:
            ux, uy = dl.unit()
            for i in range(n):
                a, b_ = max(edges[i], dl.x_lo), min(edges[i + 1], dl.x_hi)
                if b_ - a <= 1e-12:
                    continue
                q = float(dl.intensity(np.array([0.5 * (a + b_)]))[0]) * (b_ - a)
                m_ext[i] -= (float(sl.y_top[i]) - py[i]) * q * ux
    for ld in (loads or ()):
        i = min(max(int(np.searchsorted(edges, ld.x, side="right")) - 1, 0), n - 1)
        m_ext[i] -= (ld.y - py[i]) * ld.fx
        if plain_circle and ld.fy != 0.0 and ld.role in EXACT_ARM_ROLES:
            m_ext[i] += (ld.x - xm[i]) * ld.fy
    # T_j = Gx_j * y_thrust_j, marched slice by slice
    T = np.zeros(n + 1)
    for i in range(n):
        T[i + 1] = (Gx[i + 1] * py[i] + (xb[i + 1] - px[i]) * Gy[i + 1]
                    - (xb[i] - px[i]) * Gy[i] + T[i] - Gx[i] * py[i] - m_ext[i])
    try:
        y_slip = np.interp(xb, np.concatenate([[xb[0]], xm, [xb[-1]]]),
                           np.concatenate([[yb[0]], yb, [yb[-1]]]))
        if sl.sides is not None and sl.sides[1].size == n - 1:
            y_slip[1:-1] = sl.sides[2]
            y_ground = np.concatenate([[np.nan], sl.sides[0].y_top(sl.sides[1]), [np.nan]])
        else:
            y_ground = np.interp(xb, xm, sl.y_top)
    except Exception:  # noqa: BLE001 - diagnostic only
        return None
    scale = max(1e-9, float(np.sum(np.abs(W)))) * max(
        1e-9, float(np.nanmax(sl.y_top) - np.nanmin(yb)))
    eps = 1e-6 * max(1e-9, float(np.max(np.abs(Gx))))
    y_t = np.full(n + 1, np.nan)
    ok = np.abs(Gx) > eps
    ok[0] = ok[-1] = False
    y_t[ok] = T[ok] / Gx[ok]
    return {"x": xb, "y_slip": y_slip, "y_ground": y_ground, "E": Gx, "X": X,
            "y_thrust": y_t, "closure": float(T[-1] / scale), "lam": float(lam)}


#: Warn when the line of thrust of an accepted Spencer/GLE root lies outside
#: the sliding mass on every slice boundary where it is defined (decided by
#: the project owner on 16 Dec 2026, closing GitHub issue #5).  Nothing is
#: rejected: on the 409 critical Spencer/GLE solutions of the 15 Dec batch
#: every candidate rejection rule (thrust outside on any core boundary, on
#: most boundaries, median below the slip surface, on all boundaries) also
#: rejected solutions that match published values (results/
#: thrust_line_study.json; verification/thrust_line_rules.py).  The warning
#: fires on 17 of the 409: four more than 5% below their published values
#: (#015, #072 2b Spencer, #090-2 Spencer and GLE; non-circular), four
#: flagged within 5% (#087-1 Spencer, #087-2 both, #094-2 Spencer), seven
#: without a published value (#015 GLE, five #038 circles, #076 GLE) and two
#: that match theirs: the infinite-slope GLE solutions #079 and #081, whose
#: thrust heights range from -20 to +21 times the height of the mass.
MP_THRUST_DIAGNOSTIC = True

#: Reject a Spencer/GLE root on a NON-CIRCULAR surface when |lambda| exceeds
#: this value AND the line of thrust lies outside the sliding mass on every
#: boundary where it is defined (status MP_THRUST_STEEP).  None: off (the
#: default).  Tested 23-24 Dec 2026 and NOT adopted (owner's decision): with
#: it on, the re-search of #062-dry-noncirc moved to a neighbouring surface
#: whose Spencer root has lambda 5.95 and the thrust inside on one boundary
#: (0.6043 vs published 0.999), and #072 case 2b Spencer rose only to 1.162
#: (lambda 0.81; published 1.632).  The sign of lambda relative to the
#: sliding direction does not separate spurious from correct roots either
#: (#072 spurious and #089-2 / #093-2 correct are both positive).  Kept for
#: diagnosis; the spurious roots stay a known limitation (issue #5).  Each condition alone
#: rejects solutions that match published values (|lambda| > 1: the circles
#: #090-1, #043-circ, #093-2 Spencer; thrust outside everywhere: the
#: infinite-slope GLE circles #079 and #081, see MP_THRUST_DIAGNOSTIC).  Both
#: together, on non-circular surfaces, match only #072 case 2b Spencer
#: (lambda +5.33, 0.906 vs 1.632) and #015 Spencer (+1.13, 0.304 vs 0.414)
#: among the 409 critical solutions of results/thrust_line_study.json, and
#: the #062-dry-noncirc Spencer minimum of the Webster re-search (lambda 5.5,
#: 0.619 vs 0.999, on a surface with 78.5 deg concave kinks).  Requires
#: MP_THRUST_DIAGNOSTIC (the thrust line is computed there).
MP_THRUST_LAMBDA_REJECT: float | None = None


def thrust_inside(tl: dict | None) -> tuple[int, int] | None:
    """(boundaries with the thrust inside the sliding mass, boundaries where
    it is defined) for a :func:`thrust_line` result; interior boundaries in
    compression with a positive mass height count as defined."""
    if tl is None:
        return None
    ys, yg, yt, E = (np.asarray(tl[k], float) for k in ("y_slip", "y_ground", "y_thrust", "E"))
    emax = float(np.max(np.abs(E))) if E.size else 0.0
    h = yg - ys
    j = np.arange(1, E.size - 1)
    ok = j[np.isfinite(yt[j]) & np.isfinite(h[j]) & (h[j] > 1e-9)
           & (E[j] > 1e-6 * max(emax, 1e-9))]
    r = (yt[ok] - ys[ok]) / h[ok]
    return int(np.sum((r >= 0.0) & (r <= 1.0))), int(ok.size)


def _interslice_admissible(sl: "SliceSet", arrays, F, lam, f_slice) -> bool:
    """True unless the smallest ratio of mobilised boundary strength to
    interslice shear is below :data:`MP_INTERSLICE_MIN_RATIO` (see
    :data:`MP_INTERSLICE_STRENGTH`); True when the boundary data are
    unavailable (the check is then not applied)."""
    d = interslice_margin(sl, arrays, F, lam, f_slice)
    return d is None or d[0] >= MP_INTERSLICE_MIN_RATIO


#: search the edge of the finite region of the moment residual for a
#: bracket (1 Dec 2026, #087-1); see morgenstern_price_solve
MP_EDGE_BRACKET = True

#: search a switch of the lambda branch between two scan points for brackets
#: on each side of it (13 Dec 2026, #085; see morgenstern_price_solve).
#: Triggered when lambda differs by more than MP_BRANCH_JUMP_SCAN between
#: neighbouring scan points; a switch is taken as real when lambda still
#: differs by more than MP_BRANCH_JUMP_FINAL across the bisected interval
#: (relative width 1e-9), far more than a continuous branch moves there.
#: The trigger only decides where the extra evaluations are spent: a steep
#: but continuous branch is bisected for nothing and then treated as before.
MP_BRANCH_BRACKET = True
MP_BRANCH_JUMP_SCAN = 0.1
MP_BRANCH_JUMP_FINAL = 1e-3
#: Before that bisection, follow lambda(F) from one scan point to the next
#: (_kernels.lambda_follow; 1 Jan 2027, speed).  If it connects the two there is
#: no jump, which the bisection needs about ten evaluations to find: 99% of
#: 28,642 cases in an ACADS 1(a) path search.  If not, the bisection runs as
#: before.
#: Not always bitwise the former result: where E(lambda) = 0 has two roots the
#: bisection can meet the second one at a midpoint and take it for a switch.  In
#: 37,520 solves from 274 verification models: 3 F within 1e-12, 6 failures
#: with no_root_in_range instead of not_converged, all others equal.
MP_BRANCH_FOLLOW = True

#: Variant of the F scan of morgenstern_price_solve (13 Dec 2026, #085):
#: "normal"; ("shift", s) (every scan point moved up by the fraction s of a
#: step); ("fine", k) (k times as many steps over the same range).  Set only through
#: :func:`mp_scan_variant`, which the non-circular search uses to test whether
#: a new minimum depends on the scan (brink.ncsearch.scan_robust).
#: Why: two roots of the moment residual inside one scan step give no sign
#: change, so the root with the smallest |lambda| can be invisible; an
#: optimiser then parks the surface where that root sits just above a scan
#: point (#085 active, non-circular: Spencer minima 1.10001, 1.20000,
#: 1.25000 with seven seeds; with the scan shifted these surfaces have no
#: root at all).
_MP_SCAN = "normal"


class mp_scan_variant:
    """Context manager: solve Spencer/GLE with another F scan (see
    :data:`_MP_SCAN`).  Not thread-safe (a module setting)."""

    def __init__(self, variant):
        ok = variant == "normal" or (
            isinstance(variant, tuple) and len(variant) == 2
            and ((variant[0] == "shift" and 0.0 < variant[1] < 1.0)
                 or (variant[0] == "fine" and int(variant[1]) == variant[1] and variant[1] >= 2)))
        if not ok:
            raise ValueError(f"unknown scan variant {variant!r}")
        self.variant = variant

    def __enter__(self):
        global _MP_SCAN
        self._old, _MP_SCAN = _MP_SCAN, self.variant
        return self

    def __exit__(self, *exc):
        global _MP_SCAN
        _MP_SCAN = self._old
        return False


def _mp_scan_grid(lo: float, hi: float, n: int) -> np.ndarray:
    """The F scan points of morgenstern_price_solve in the current variant."""
    if _MP_SCAN == "normal":
        return np.linspace(lo, hi, n)
    kind, x = _MP_SCAN
    if kind == "shift":
        h = x * (hi - lo) / (n - 1)
        return np.linspace(lo + h, hi + h, n)
    return np.linspace(lo, hi, int(x) * (n - 1) + 1)


#: Spencer and GLE with passive supports on a non-circular surface (observed
#: rule, adopted by the project owner on 3 Dec 2026; see
#: :func:`_mp_passive_horizontal`).  Without the flag: the T_N / T_S
#: decomposition (reinforcement.apply_supports).
MP_PASSIVE_HORIZONTAL = True


def _mp_passive_horizontal(sl: SliceSet, f_kind, tol, max_iter, f_seed, loads, circle,
                           kh, distributed) -> "Solution | None":
    """Spencer / GLE with passive supports on a non-circular surface, as
    Slide's solved #087-2 shows (surface #5031, 14 geotextile layers;
    observed, not documented): passive supports on the RESISTING side of both
    equations, consistent with the Bishop rule (:func:`_passive_form`, support
    moment about the axis resisting) and the Janbu rule
    (:data:`JANBU_PASSIVE_HORIZONTAL`, horizontal component resisting).

    * every support's FULL force vector acts on the slice it crosses (its
      vertical part in full);
    * the horizontal force balance carries the supports' horizontal
      components divided by F: Slide's printed slice forces leave a
      horizontal residual of exactly -(1 - 1/F) sum(H) (Spencer 8.550 kN
      against 8.549, GLE 8.572 against 8.573), on the crest-end slice;
    * the moment balance carries the supports' moment about the surface's
      axis divided by F: Slide's state then closes to -0.69 kN m (the soil
      and support moments are -1583 and +1701 kN m).

    Implemented as the full vectors plus one horizontal load
    Q = -(1 - 1/F) sum(H) on the crest-end slice, on the line
    y = y_axis - M_sup / sum(H), whose moment about the axis is then
    (1/F - 1) M_sup; F from a damped fixed point.  On #5031: Spencer 1.0753
    (Slide 1.07484), GLE 1.0755 (Slide 1.07506); the T_N / T_S decomposition
    gives 1.0436 / 1.0465.  Needs the axis (model or automatic); without one
    returns None and the caller keeps the decomposition.
    """
    if not getattr(circle, "axis_defined", False):
        return None
    pf = _passive_form(sl, loads, circle, force_only=True)
    if pf is None:
        return None
    sl0, base_loads, pas = pf
    xa, ya = float(circle.xc), float(circle.yc)
    H = float(sum(q.fx for q in pas))
    # moment of the support vectors about the axis, counter-clockwise positive
    M_sup = float(sum((q.x - xa) * q.fy - (q.y - ya) * q.fx for q in pas))
    y_line = ya - M_sup / H if abs(H) > 1e-12 else ya
    # the crest-end slice (Slide puts the residual there); the slope descends
    # towards the toe, slide_sign -1: to the left
    if sl.slide_sign < 0:
        x_crest = sl.x_right - 1e-9 * max(1.0, abs(sl.x_right))
    else:
        x_crest = sl.x_left + 1e-9 * max(1.0, abs(sl.x_left))

    def solve(F_):
        q = PointLoad(fx=-(1.0 - 1.0 / F_) * H, fy=0.0, x=x_crest, y=y_line, role="support")
        return morgenstern_price_solve(sl0, f_kind, tol, max_iter, F_,
                                       list(base_loads or []) + [q], circle, kh, distributed)

    if f_seed is None or not np.isfinite(f_seed) or f_seed <= 0:
        f_seed = janbu_simplified(sl, loads=loads, circle=circle, kh=kh, distributed=distributed)
    F = float(f_seed) if np.isfinite(f_seed) and f_seed > 0 else 1.0
    for it in range(200):
        s = solve(F)
        if not s.ok:
            return s
        if abs(s.F - F) < 1e-10:
            return Solution(s.F, s.status, it + 1, s.warnings, s.normals)
        F = 0.5 * F + 0.5 * s.F
    return Solution.fail(SolveStatus.NOT_CONVERGED, 200)


#: largest spread of sin(alpha) over the slices for which the bases count as
#: parallel (a planar surface) in :func:`_mp_parallel_bases`
MP_PARALLEL_SIN_TOL = 1e-9


def _mp_parallel_bases(arrays, f_slice, grid) -> tuple[float, float] | None:
    """Spencer/GLE on a surface whose slice bases are all parallel (a single
    plane): (F, lambda), or None when the bases are not parallel or no root
    is found.

    (15 Dec 2026, from GeoStudio's 'Limit Equilibrium Formulation', analysis 2:
    SLOPE/W 2.6127, brink no root.)  With parallel bases the interslice forces
    cancel in the force balance of the whole mass, so force equilibrium fixes
    F independently of lambda: the closing interslice force E(F, lambda) is
    zero at the same F for every lambda, and nowhere else.  The usual solve
    (lambda from E = 0 for each trial F, then F from moment equilibrium) then
    finds no lambda at any trial F but that one.  Here the order is reversed:
    F from E(F, 0) = 0 on the scan grid (Brent), checked to close E at
    lambda = -1 and 1 as well; then lambda from moment equilibrium at that F,
    scanned outward from 0 in steps of 0.05 up to |lambda| = 6, stopping at
    the first pole on each side (as :func:`_solve_lambda`), the smaller
    |lambda| of the two sides taken (a tie: the positive one).  This is the
    crossing of the equilibrium curves Fm(lambda) and Ff(lambda) = const.
    The caller applies the usual admissibility checks to the result."""
    sa = np.asarray(arrays["sin_a"], dtype=float)
    if sa.size < 2 or float(np.ptp(sa)) > MP_PARALLEL_SIN_TOL:
        return None
    W = max(1.0, float(np.sum(np.abs(arrays["W"]))))

    def E(F, lam):
        v = _E_of(arrays, float(F), float(lam), f_slice)
        return v if v is not None and np.isfinite(v) else np.nan

    vals = [E(F, 0.0) for F in grid]
    F_root = None
    for (Fa, va), (Fb, vb) in zip(zip(grid, vals), zip(grid[1:], vals[1:])):
        if np.isfinite(va) and np.isfinite(vb) and va * vb <= 0.0:
            try:
                F_root = float(brentq(lambda F: E(F, 0.0), float(Fa), float(Fb),
                                      xtol=1e-12, maxiter=200))
            except (ValueError, RuntimeError):
                F_root = None
            break
    if F_root is None or F_root <= 0.0:
        return None
    if any(not abs(E(F_root, lam)) <= 1e-9 * W for lam in (-1.0, 1.0)):
        return None                     # force equilibrium depends on lambda after all

    def M(lam):
        o = _march_flat(arrays, F_root, float(lam), f_slice)
        return np.nan if o is None or not np.isfinite(o[0]) else float(o[0])

    m0 = M(0.0)
    if not np.isfinite(m0):
        return None
    if m0 == 0.0:
        return F_root, 0.0
    best = None
    for side in (1.0, -1.0):
        a, ma = 0.0, m0
        for k in range(1, 121):
            b = side * 0.05 * k
            mb = M(b)
            if not np.isfinite(mb):
                break                   # a pole: no admissible root beyond it
            if ma * mb <= 0.0:
                lo, hi = sorted((a, b))
                try:
                    lam = float(brentq(M, lo, hi, xtol=1e-13, maxiter=200))
                except (ValueError, RuntimeError):
                    break
                if best is None or abs(lam) < abs(best):
                    best = lam
                break
            a, ma = b, mb
    if best is None:
        return None
    return F_root, best


def morgenstern_price_solve(
    sl: SliceSet,
    f_kind: str = "constant",
    tol: float = 1e-10,
    max_iter: int = 60,
    f_seed: float | None = None,
    loads=None,
    circle=None,
    kh: float = 0.0,
    distributed=None,
) -> Solution:
    """Morgenstern--Price factor of safety with solver status.
    ``f_kind='constant'`` gives Spencer's method; ``'half_sine'`` gives the
    half-sine interslice function ("GLE" in Slide).  The lambda solve is
    warm-started from the previous iterate, which is what makes repeated
    evaluations over a search grid affordable.
    """
    return _mp_solve(sl, f_kind, tol, max_iter, f_seed, loads, circle, kh, distributed)


#: A second Spencer/GLE solution on a non-circular surface without supports
#: (30 Dec 2026).  The equations can have two admissible solutions there, a
#: false one with strong interslice tension and a reversed interslice shear
#: (lambda > 0) and the one Slide reports (#078 case 3b: 0.60 and 2.64 on one
#: surface).  The F scan covers 0.5 to 2 times the start value (Janbu) and
#: misses the second one when it lies higher.  Above this ratio of largest
#: interslice tension to largest interslice force, MP_SECOND_FACTOR times the
#: start value is scanned too and the solution with the least tension is
#: taken.  None: off.  Not used with supports: on reinforced walls Slide
#: itself reports solutions with strong tension and lambda > 0; nor with a
#: horizontal point load, which can act like a support (on a vertical cut a
#: solution within 3% of Janbu was rejected).
MP_SECOND_TENSION: float | None = 0.1
MP_SECOND_FACTOR = 4.0
#: (lambda, tension ratio) above both of which the solution that is left is
#: not accepted (status MP_FALSE_SOLUTION), same surfaces.  On two random
#: samples of Slide's own surfaces (12 solved models without supports) none of
#: the 1637 solutions within 7% of Slide's has these properties (largest lambda
#: 0.10); of the 196 solutions that have them, Slide reports another value for 174
#: and none for 22.  With (0.2, 0.2) the optimiser stopped right at the limit
#: (#078 case 3b).  Observed, brink's own choice.  None: off.
MP_FALSE_SIGNATURE: tuple | None = (0.15, 0.1)


def _interslice_tension(sl, sol: "Solution") -> float:
    """Largest interslice tension of a Morgenstern--Price solution divided by
    its largest interslice normal force (0: compression on every boundary)."""
    arrays, f_slice, lam = sol.mp_state
    E = -sl.slide_sign * _march_EX(arrays, sol.F, lam, f_slice)[0][1:-1]
    top = float(np.max(np.abs(E))) if E.size else 0.0
    return max(0.0, -float(np.min(E))) / top if top > 0.0 else 0.0


def _mp_solve(sl, f_kind, tol, max_iter, f_seed, loads, circle, kh, distributed,
              every: bool = False):
    """The body of :func:`morgenstern_price_solve`; with ``every`` the list of
    all admissible solutions of the scan (see MP_SECOND_TENSION)."""
    if sl.envelope is not None:
        return _with_envelope(sl, lambda s_: morgenstern_price_solve(
            s_, f_kind, tol, max_iter, f_seed, loads, circle, kh, distributed))
    if (MP_PASSIVE_HORIZONTAL and sl.passive and getattr(circle, "general", False)
            and not getattr(circle, "composite", False)):
        _s = _mp_passive_horizontal(sl, f_kind, tol, max_iter, f_seed, loads, circle,
                                    kh, distributed)
        if _s is not None:
            return _s
    # The Morgenstern--Price moment residual is not monotone far from the
    # solution, so an unseeded wide scan can bracket a spurious sign change and
    # return a meaningless root (observed: F = 0.30 on an ACADS 1(c) circle).
    # Bishop's simplified factor is an independent, always-available estimate
    # that sits within a few per cent of the rigorous value, so it is used as
    # the default seed whenever the caller does not supply one.
    if f_seed is None or not np.isfinite(f_seed):
        if getattr(circle, "general", False) and not getattr(circle, "composite", False):
            # no Bishop on a general surface without an axis: seed from Janbu
            f_seed = janbu_simplified(sl, loads=loads, circle=circle, kh=kh,
                                      distributed=distributed)
        else:
            f_seed = bishop(sl, loads=loads, circle=circle, kh=kh, distributed=distributed)

    arrays = _mp_slice_arrays(sl, loads=loads, circle=circle, kh=kh,
                              distributed=distributed)
    if circle is not None:
        arrays["radius"] = circle.R
    plain_circle = isinstance(circle, Circle)
    n = arrays["cos_a"].size
    # Interslice function argument: the normalised x of each slice boundary,
    # (x - x_left) / (x_right - x_left).  Until 29 Nov 2026 the boundary
    # *index* was used (linspace(0, 1, n + 1)), which equals x only for equal
    # slice widths; with slice edges on material boundaries the widths differ
    # and the half-sine was distorted (GLE on #008: +0.75 % against Slide).
    if INTERSLICE_X == "x":
        edges = sl.x_left + np.concatenate([[0.0], np.cumsum(sl.b)])
        x = (edges - edges[0]) / (edges[-1] - edges[0])
    else:
        x = np.linspace(0.0, 1.0, n + 1)
    if f_kind == "constant":
        f_bounds = np.ones(n + 1)
    elif f_kind == "half_sine":
        f_bounds = np.sin(np.pi * x)
        f_bounds[0] = f_bounds[-1] = 1e-3
    else:
        raise ValueError(f"unknown interslice function {f_kind!r}")
    # The march computes, for slice i, the interslice force on its RIGHT-hand
    # boundary, x_{i+1}: X_{i+1} = lambda f(x_{i+1}) E_{i+1}.  Until 30 Nov 2026
    # f_bounds[:n] was passed, i.e. f at the slice's LEFT boundary, shifting
    # the function by one slice (no effect on Spencer, f = 1).  Slide's solved
    # #008: GLE 1.26163; 1.25991 before, 1.26162 now.
    f_slice = f_bounds[1:]
    f_slice_c = np.ascontiguousarray(f_slice, dtype=np.float64)
    lam_hint = 0.0
    history: list[tuple[float, float, float]] = []   # (F, lambda, residual)
    last_lam = [float("nan")]
    def residual(F: float) -> float:
        nonlocal lam_hint
        r, lam = _moment_at(arrays, float(F), f_slice, lam_hint)
        last_lam[0] = float(lam)
        if np.isfinite(lam):
            lam_hint = lam
            history.append((float(F), float(lam), float(r)))
        return r
    # All roots of the moment residual in a range around the seed; of the
    # admissible ones, the one with the smallest |lambda| is returned
    # (29 Nov 2026, decided by the project owner).  The moment equation can
    # have several roots on one surface (#007 block-search surface: F = 1.125
    # with lambda = +0.49 and F = 1.33 with lambda = -0.12); the root closest to
    # lambda = 0 is the continuation of the lambda = 0 (Bishop / Janbu-like)
    # state, which an iteration started at lambda = 0 reaches.  Until then the
    # first sign change scanning upward from 0.85 x seed was taken.
    if f_seed is not None and np.isfinite(f_seed) and f_seed > 0.05:
        grid = _mp_scan_grid(0.5 * f_seed, 2.0 * f_seed, 31)
    else:
        grid = _mp_scan_grid(0.3, 4.0, 75)
    brackets = []
    prev_F = prev_r = None
    prev_lam = float("nan")
    last_nan = None
    # the scan and its roots run without the floor (compiled, fast), whether
    # or not it applies: a root with no tension slice is a root with the floor
    # too (the floor is inactive there) and joins the candidates below
    arrays["floor"] = False
    for F in grid:
        r = residual(float(F))
        lam_F = last_lam[0]
        if not np.isfinite(r):
            prev_F = prev_r = None
            last_nan = float(F)
            continue
        if (MP_BRANCH_BRACKET and prev_r is not None
                and abs(lam_F - prev_lam) > MP_BRANCH_JUMP_SCAN
                and not (MP_BRANCH_FOLLOW and _kernels.HAVE_NUMBA
                         and _kernels.lambda_follow(
                             *_kernel_arrays(arrays), f_slice_c, float(prev_F), float(prev_lam),
                             float(F), float(lam_F)))):
            # lambda jumps between two scan points: E(lambda) = 0 changed
            # branch (13 Dec 2026, #085).  The residual is continuous on each
            # side of the switch but not across it, so a root lying between
            # the switch and a scan point gives no sign change between the
            # two points (#085 active GLE: branch switch at F = 1.1495, root
            # 1.1875; found only when a scan point fell in that window).
            # Bisect to the switch and test each side on its own.
            a_, ra, la = prev_F, prev_r, prev_lam
            b_, rb, lb = float(F), r, lam_F
            for _ in range(40):
                m_ = 0.5 * (a_ + b_)
                rm = residual(m_)
                lm = last_lam[0]
                if not np.isfinite(rm):
                    break          # a non-finite gap: no root information
                if abs(lm - lb) < abs(lm - la):
                    b_, rb, lb = m_, rm, lm
                else:
                    a_, ra, la = m_, rm, lm
                if b_ - a_ <= 1e-9 * max(1.0, b_):
                    break
                if abs(lb - la) <= MP_BRANCH_JUMP_FINAL:
                    # (15 Dec 2026, speed) lambda already agrees across the
                    # interval: no jump, only a steep lambda(F).  Further
                    # halving keeps that (the difference does not grow where
                    # lambda is monotone on the interval), and only the
                    # outcome below is used, so stop here.  Until now every
                    # such case was bisected to 1e-9: 44-83% of all moment
                    # evaluations on #043-circ, #085 active, #015.
                    break
            if abs(lb - la) > MP_BRANCH_JUMP_FINAL:
                if prev_r * ra <= 0.0 and a_ > prev_F:
                    brackets.append((prev_F, a_))
                if rb * r <= 0.0 and b_ < float(F):
                    brackets.append((b_, float(F)))
            elif prev_r * r <= 0.0:
                # no jump after all: lambda only varies steeply
                brackets.append((prev_F, float(F)))
            prev_F, prev_r, prev_lam = float(F), r, lam_F
            continue
        if MP_EDGE_BRACKET and prev_r is None and last_nan is not None:
            # The residual is finite only from somewhere between the last
            # non-finite grid point and this one: find that edge (bisection
            # on finiteness) and test the sign there, so that a root lying
            # just inside the finite region is not missed (1 Dec 2026: #087-1,
            # Slide's Spencer circle; the root 1.0925 sits in a finite window
            # about 0.01 wide that the 31-point grid may or may not hit).
            a_, b_, rb = last_nan, float(F), r
            for _ in range(40):
                m_ = 0.5 * (a_ + b_)
                rm = residual(m_)
                if np.isfinite(rm):
                    b_, rb = m_, rm
                else:
                    a_ = m_
                if b_ - a_ <= 1e-9 * max(1.0, b_):
                    break
            if rb * r <= 0.0 and b_ < float(F):
                brackets.append((b_, float(F)))
        elif prev_r is not None and prev_r * r <= 0.0:
            brackets.append((prev_F, float(F)))
        prev_F, prev_r, prev_lam = float(F), r, lam_F
    janbu_ok: list[bool] = []

    def _m_alpha_ok_at_janbu() -> bool:
        """m_alpha >= MP_D_MIN on every slice at the Janbu simplified F
        (MP_D_RATIO; computed once per solve, only when needed)."""
        if not janbu_ok:
            Fj = janbu_simplified(sl, loads=loads, circle=circle, kh=kh, distributed=distributed)
            janbu_ok.append(bool(np.isfinite(Fj)) and float(np.min(
                arrays["cos_a"] + arrays["sin_a"] * arrays["t"] / Fj)) >= MP_D_MIN)
        return janbu_ok[0]

    def _accept(root, lam, it):
        """The admissibility and equilibrium checks of a root ``root`` with
        interslice scaling ``lam``: (Solution, lambda)."""
        if not np.isfinite(lam):
            return Solution.fail(SolveStatus.ADMISSIBILITY_UNCHECKED, it), float('nan')
        if MP_LAMBDA_MAX is not None and abs(lam) > MP_LAMBDA_MAX:
            # (14 Dec 2026) outside the admitted interslice scaling
            return Solution.fail(SolveStatus.MP_LAMBDA_RANGE, it), float(lam)
        march = _march_flat(arrays, root, lam, f_slice, want_normals=True)
        if march is None:
            return Solution.fail(SolveStatus.ADMISSIBILITY_UNCHECKED, it), float('nan')
        # Equilibrium check: the returned F must satisfy moment equilibrium.  When
        # lambda jumps between branches of E(lambda) = 0, the moment residual jumps
        # too, and a bracketing method can close onto that discontinuity -- a sign
        # change that is not a root.  Until 27 Nov 2026 such an F was returned
        # (a #002 circle: 1.8244, relative residual 1.7e-4 on either branch; the
        # true root on the followed branch is 1.8256, residual 6e-8).
        if abs(march[0]) > 1e-5 * max(1.0, float(np.sum(np.abs(arrays["W"])))):
            return Solution.fail(SolveStatus.NOT_CONVERGED, it), float('nan')
        # Denominator check (28 Nov 2026; criterion chosen by the project owner).
        # The march solves each slice's N' and interslice shear X together; the
        # combined denominator of N' is
        #     D = m_alpha + lambda f (cos a tan(phi)/F - sin a),
        #     m_alpha = cos a + sin a tan(phi)/F,
        # i.e. Bishop's m_alpha extended with the interslice inclination (D equals
        # m_alpha at lambda = 0).  Where D -> 0, N' blows up; roots found there are
        # artefacts that a minimum over a search grid seeks out (a #082 circle:
        # Bishop 1.787, Spencer 1.792, GLE 1.523 with D = 0.002 and
        # N' = -2.2e7 kN/m).  Whitman & Bailey (1967; also Duncan & Wright) regard
        # results with m_alpha < 0.2 as unreliable; the same limit is applied to D.
        # Measured on physical solutions that match published values (#024, #036,
        # #044, #052, #078, #082 Spencer): min D >= 0.35.  Bishop is unchanged.
        # with MP_STRENGTH_FLOOR the check keeps the friction form on floored
        # slices too, as Bishop's m_alpha check does (STRENGTH_FLOOR): with
        # tan(phi) = 0 a steep floored base (cos a = 0.17-0.19 on the crest
        # slices of #091-2 #3364) would reject Slide's solution (D = 0.11)
        _ca, _sa, _t = arrays["cos_a"], arrays["sin_a"], arrays["t"]
        _ma = _ca + _sa * _t / root
        _D = _ma + lam * f_slice * (_ca * _t / root - _sa)
        _d_min, _ma_min = float(np.min(_D)), float(np.min(_ma))
        if _d_min < MP_D_MIN and not (
                MP_D_RATIO is not None and plain_circle and _ma_min >= MP_D_MIN
                and _d_min >= MP_D_RATIO * _ma_min and _m_alpha_ok_at_janbu()):
            return Solution.fail(SolveStatus.MP_DENOMINATOR, it), float('nan')
        if MP_INTERSLICE_STRENGTH and not _interslice_admissible(sl, arrays, root, lam, f_slice):
            return Solution.fail(SolveStatus.MP_INTERSLICE_SHEAR, it), float('nan')
        # (Until 27 Nov 2026 this unpacked the closing interslice force E as if it
        # were N', so the base-normal check never ran.)
        # A tensile N' on a few slices is reported as a warning, not a rejection:
        # Morgenstern--Price commonly carries a small tension zone at the crest
        # (VP1's published GLE circle: N' = -0.031 kN on the last 0.87 kN slice of
        # a 948 kN mass), and rejecting it would reject the published solution.
        # The warning is carried in the Solution so reports and the GUI can show it.
        _res, _e, N_eff = march
        W = arrays["W"]
        scale = 1e-6 * max(1.0, float(np.sum(np.abs(W))))
        neg = [i for i, v in enumerate(N_eff) if v < -scale]
        warnings: tuple[str, ...] = ()
        if neg:
            k = min(neg, key=lambda i: N_eff[i])
            warnings = (f"tensile effective base normal on {len(neg)} of {len(N_eff)} "
                        f"slices (most tensile: slice {k + 1}, N' = {N_eff[k]:.4g} kN/m)",)
        if MP_INTERSLICE_DIAGNOSTIC:
            d = interslice_margin(sl, arrays, root, lam, f_slice)
            if d is not None and d[0] < 1.0:
                warnings = warnings + (
                    f"interslice shear exceeds the boundary strength mobilised at F on "
                    f"{d[1]} of {d[2]} slice boundaries (smallest ratio of strength to "
                    f"shear {d[0]:.2f}; lambda = {lam:.3g}). Mild violations occur in "
                    f"accepted solutions (ACADS 1(a) GLE: 0.93); strong ones (ratio "
                    f"well below 1) indicate a root that may not be physically "
                    f"admissible -- compare with the other methods on this surface",)
        sol_ = Solution(root, SolveStatus.CONVERGED, it, warnings, normals=np.asarray(N_eff),
                        mp_state=(arrays, f_slice, float(lam)))
        if MP_THRUST_DIAGNOSTIC:
            try:
                ti = thrust_inside(thrust_line(sl, sol_, loads, circle, kh, distributed))
            except Exception:  # noqa: BLE001 - a diagnostic never fails a solve
                ti = None
            if ti is not None and ti[1] > 0 and ti[0] == 0:
                if (MP_THRUST_LAMBDA_REJECT is not None and abs(lam) > MP_THRUST_LAMBDA_REJECT
                        and not isinstance(circle, Circle)
                        and not getattr(circle, "composite", False)):
                    return Solution.fail(SolveStatus.MP_THRUST_STEEP, it), float('nan')
                from dataclasses import replace as _replace
                sol_ = _replace(sol_, warnings=sol_.warnings + (
                    f"the line of thrust lies outside the sliding mass on all {ti[1]} slice "
                    f"boundaries where it is defined (lambda = {lam:.3g}); such roots were "
                    f"far below the published values in the verification set (issue #5), "
                    f"although some correct solutions also have their thrust partly outside: "
                    f"compare with the other methods on this surface",))
        return sol_, lam

    # Parallel bases (a planar surface): the lambda-for-each-F route is
    # ill-posed there (E(F, lambda) = 0 only at one F, for every lambda), and
    # round-off in the base angles can give it spurious brackets (SLOPE/W's
    # planar surface as 31 collinear points: sin(alpha) spread 2e-14,
    # 'not converged'), so F and lambda are solved the other way round.
    planar = (_mp_parallel_bases(arrays, f_slice, grid)
              if float(np.ptp(arrays["sin_a"])) <= MP_PARALLEL_SIN_TOL else None)
    if not brackets and planar is None and MP_STRENGTH_FLOOR is not True:
        return Solution.fail(SolveStatus.NO_ROOT_IN_RANGE)
    if planar is not None:
        sol_p, _ = _accept(planar[0], planar[1], 0)
        if sol_p.ok:
            from dataclasses import replace as _replace
            sol_p = _replace(sol_p, warnings=sol_p.warnings + (
                "all slice bases are parallel (a planar surface): horizontal force "
                "equilibrium does not depend on lambda, so F was found from force "
                "equilibrium alone and lambda from moment equilibrium at that F",))
        return sol_p

    def _root_in(lo, hi):
        nonlocal lam_hint
        f_lo = residual(lo)
        it = 0
        # Brent's method on the bracket [lo, hi] (same root, |error| < tol, far
        # fewer moment evaluations than bisection); bisection below remains the
        # fallback when a residual inside the bracket is not finite.
        def r_or_raise(F_):
            v = residual(float(F_))
            if not np.isfinite(v):
                raise ValueError("non-finite residual")
            return v
        brent_root = None
        try:
            brent_root, rr = brentq(r_or_raise, lo, hi, xtol=tol, rtol=4 * np.finfo(float).eps,
                                    maxiter=max_iter, full_output=True, disp=False)
            if rr.converged:
                it = rr.iterations
            else:
                brent_root = None
        except (ValueError, RuntimeError):
            brent_root = None
        if brent_root is not None:
            root = float(brent_root)
        else:
            for it in range(1, max_iter + 1):
                mid = 0.5 * (lo + hi)
                f_mid = residual(mid)
                if not np.isfinite(f_mid):
                    lo = mid
                    f_lo = residual(lo)
                    continue
                if f_lo * f_mid <= 0.0:
                    hi = mid
                else:
                    lo, f_lo = mid, f_mid
                if hi - lo < tol:
                    break
            else:
                return Solution.fail(SolveStatus.NOT_CONVERGED, max_iter), float('nan')
            root = 0.5 * (lo + hi)

        # Admissibility guard: at the solution every slice base must carry a
        # compressive effective normal.  A root that violates this is a numerical
        # artefact of the interslice march, not an equilibrium state; report it as
        # not admissible rather than returning a plausible-looking number.
        # lambda at the root, warm-started from the iterate nearest to the root:
        # E(lambda) can have more than one root, and the branch the iteration
        # followed into the root is the one that belongs to this F.
        if history:
            lam_hint = min(history, key=lambda h: abs(h[0] - root))[1]
        lam = _solve_lambda(arrays, root, f_slice, lam_hint=lam_hint)
        return _accept(root, lam, it)
    results = [_root_in(lo_, hi_) for lo_, hi_ in brackets]
    if MP_STRENGTH_FLOOR is True:
        # A root of the scan without the floor that has no tension slice is
        # a root with the floor too (the floor is inactive there): it is kept
        # and the floored roots are not searched.  Slide does the same on
        # #091-2 #2346 (all its base normals positive, F 0.9805; brink 0.9927,
        # the 1.2% left is the moment balance, 1.6 kN m at Slide's state).
        # Picking the floored root with the smaller |lambda| there gave 0.858.
        # Only when every such root has a tension slice: the floored roots,
        # by a scan of the moment residual around each of them and on every
        # branch of E = 0 (_mp_branch_roots: the floor can create roots the
        # scan does not follow, a fold on #091-2 #3364).  All are checked
        # again with the floor active.
        arrays["floor"] = True
        cands, tense = [], []
        for sol_, lam_ in results:
            if sol_.ok and sol_.normals is not None:
                strength = arrays["c"] * arrays["l"] + arrays["t"] * np.asarray(sol_.normals)
                if bool(np.all(strength >= 0.0)):
                    cands.append((sol_.F, lam_))
                else:
                    tense.append(sol_.F)
        kept = [r_ for r_ in (_accept(F_, l_, 0) for F_, l_ in cands) if r_[0].ok]
        if kept:
            results = kept
        else:
            cands = []
            for F_ in tense:
                # a root with a tension slice is not a root with the floor:
                # scan the moment residual with the floor around it (the
                # floored root moves; on #087-2 / #090-2 the branch search
                # alone missed it on 7 and 11 of 60 Slide surfaces)
                cands += _mp_floor_scan(arrays, f_slice, 0.85 * F_, 1.15 * F_)
            if f_seed is not None and np.isfinite(f_seed) and f_seed > 0.05:
                fgrid = np.linspace(0.5 * f_seed, 2.0 * f_seed, MP_BRANCH_F_POINTS)
            else:
                fgrid = np.linspace(0.3, 4.0, 2 * MP_BRANCH_F_POINTS)
            cands += _mp_branch_roots(arrays, f_slice, fgrid)
            results = [_accept(F_, l_, 0) for F_, l_ in cands]
        if not results:
            return Solution.fail(SolveStatus.NO_ROOT_IN_RANGE)
    good =[(sol_, lam_) for sol_, lam_ in results if sol_.ok]
    if not good:
        return results[0][0]
    if every:
        return [sol_ for sol_, _ in good]
    best, lam = min(good, key=lambda t_: abs(t_[1]))
    if (MP_SECOND_TENSION is not None and not plain_circle and best.mp_state is not None
            and not sl.passive
            and not any(ld.role not in ("", "ponded") or (ld.role == "" and ld.fx != 0.0)
                        for ld in loads or ())):
        ratio = _interslice_tension(sl, best)
        if ratio > MP_SECOND_TENSION:
            more = _mp_solve(sl, f_kind, tol, max_iter, MP_SECOND_FACTOR * f_seed, loads,
                             circle, kh, distributed, every=True)
            others = [sol_ for sol_, _ in good] + (more if isinstance(more, list) else [])
            best = min(others, key=lambda s_: _interslice_tension(sl, s_))
            if (MP_FALSE_SIGNATURE is not None and best.mp_state[2] > MP_FALSE_SIGNATURE[0]
                    and _interslice_tension(sl, best) > MP_FALSE_SIGNATURE[1]):
                return Solution.fail(SolveStatus.MP_FALSE_SOLUTION, best.iterations)
        return best
    if MP_STRENGTH_FLOOR == "circles" and plain_circle and best.normals is not None and bool(
            np.any(arrays["c"] * arrays["l"] + arrays["t"] * np.asarray(best.normals) < 0.0)):
        # The chosen root has a slice of negative strength: follow this root
        # to the equations with the floor.  Without one next to it
        # (MP_FLOOR_FOLLOW_LAM) the root stays as it is, with its warning.
        arrays["floor"] = True
        near = [r_ for r_ in _mp_floor_scan(arrays, f_slice, 0.85 * best.F, 1.15 * best.F)
                if abs(r_[1] - lam) <= MP_FLOOR_FOLLOW_LAM]
        if near:
            moved, _ = _accept(*min(near, key=lambda r_: abs(r_[1] - lam)), best.iterations)
            if moved.ok:
                return moved
        arrays["floor"] = False
    return best


# ---------------------------------------------------------------------------
# Force equilibrium with prescribed interslice inclinations
# ---------------------------------------------------------------------------
def corps1_inclination(sl: SliceSet, surface, ground=None) -> float:
    """Corps of Engineers #1: the interslice resultant is parallel to the line
    from the entrance to the exit of the slip surface (SLOPE/W "Stability
    Modeling", sec. 3.8.1; Slide2 lists the same method).  The slope of that
    line, from the surface's ends at the first and last slice edges, signed
    positive when it rises away from the toe (the sense of a positive base
    angle, ``sin_a > 0``)."""
    xl, xr = float(sl.x_left), float(sl.x_right)
    if ground is not None:
        # the ends of the sliding mass on the ground surface ("crest to toe");
        # with a tension crack the slip surface ends at the crack's bottom,
        # the line at its top (#027-3: 1.5548 against Slide's 1.555; 1.535
        # with the crack bottom; 30 Nov 2026)
        yl = float(ground.y_top(np.array([xl]))[0])
        yr = float(ground.y_top(np.array([xr]))[0])
    else:
        yl = float(np.asarray(surface.y_lower(np.array([xl])))[0])
        yr = float(np.asarray(surface.y_lower(np.array([xr])))[0])
    return -sl.slide_sign * (yr - yl) / (xr - xl)


def interslice_inclinations(method: str, sl: SliceSet, surface, ground,
                            corps1_angle: float | None = None) -> np.ndarray:
    """tan(theta) of the interslice resultant on the right-hand boundary of
    each slice (signed like ``corps1_inclination``) for the force-equilibrium
    methods (SLOPE/W "Stability Modeling", sec. 3.8-3.9):

    * ``corps1``: the line from the entrance to the exit of the slip surface;
    * ``corps2``: the ground surface at the top of the slice (the water
      surface where water stands above the ground);
    * ``lowe_karafiath``: the average of the ground surface and the slice base
      inclinations.

    The sources define the last two per slice; on a boundary between two
    slices Corps #2 takes the mean of the two slices' slopes (as Slide's
    solved #099_3 shows) and Lowe-Karafiath the mean of the two angles (equal
    to Slide's on every boundary of its solved #099_2); the last entry, on the
    closing boundary, carries no force at the root.
    """
    n = sl.n_slices
    if method == "corps1":
        if corps1_angle is not None:
            # an interslice angle given in the model (Slide file keys
            # ``corpeng_check: 1``, ``corpeng_val``: degrees; #095: 19.4,
            # which Slide's solved file applies on every boundary)
            return np.full(n, math.tan(math.radians(corps1_angle)))
        return np.full(n, corps1_inclination(sl, surface, ground))
    edges = sl.x_left + np.concatenate([[0.0], np.cumsum(sl.b)])
    yt = ground.y_top(edges)
    # Under water standing on the slope the top of the slice is the water
    # surface (Slide's slices reach it: solved #099_3, before drawdown, slice
    # tops at the reservoir level and X = 0 on every boundary; with this rule
    # Corps #2 gives 1.61161 against Slide's 1.61226 and every base normal
    # force equal; adopted by the project owner, 30 Nov 2026)
    if ground.phreatic is not None:
        yt = np.maximum(yt, ground.y_water(edges))
    top = np.arctan(-sl.slide_sign * np.diff(yt) / np.diff(edges))
    if method == "corps2":
        ang = top
    elif method == "lowe_karafiath":
        ang = 0.5 * (top + np.arctan2(sl.sin_a, sl.cos_a))
    else:
        raise ValueError(f"unknown force method {method!r}")
    if method == "corps2":
        # on a boundary the mean of the two slices' slopes (tangents): Slide's
        # X/E on every boundary of its solved #099_3, e.g. (0 + 0.112)/2 =
        # 0.056, (0.347 + 0.122)/2 = 0.235 (30 Nov 2026; the mean of the
        # angles was used before)
        tt = np.tan(ang)
        out = np.empty(n)
        out[:-1] = 0.5 * (tt[:-1] + tt[1:])
        out[-1] = tt[-1]
        return out
    bnd = np.empty(n)
    bnd[:-1] = 0.5 * (ang[:-1] + ang[1:])
    bnd[-1] = ang[-1]
    return np.tan(bnd)


#: Sign of lambda for an interslice resultant inclined like the ground, in
#: this march's frame: negative, the sense Spencer's lambda takes on a regular
#: dry slope facing either way (-0.32 on a 1:2 test slope, mirrored or not;
#: tests/test_force_methods.py).
FORCE_LAMBDA_SIGN = -1.0

#: Corps of Engineers #1/#2 and Lowe-Karafiath: a slice base whose shear
#: strength c l + N' tan(phi) would be negative carries no base shear (as
#: STRENGTH_FLOOR in Bishop, Janbu and Ordinary).  With one unknown (F) the
#: floor creates no competing roots, unlike Spencer and GLE (MP_STRENGTH_FLOOR,
#: parked).  OBSERVED: on #051's critical circle (Slide's own, 100 slices;
#: three slices in tension) Corps #2 1.42439 against Slide's 1.422 (1.3988
#: without the floor) and Lowe-Karafiath 1.28967 against 1.288; the rule
#: tau = max(0, c + sigma' tan phi) was found in Slide's result files by
#: OGR-Slip2D (github.com/samuelsl27/OGR-Slip2D, CHANGELOG_v0.1.560) and
#: matches brink's STRENGTH_FLOOR.  Adopted 26 Dec 2026.
FORCE_STRENGTH_FLOOR = True


def force_inclination_solve(sl: SliceSet, tan_incl, loads=None, circle=None,
                            kh: float = 0.0, distributed=None, f_seed: float | None = None,
                            tol: float = 1e-10, max_iter: int = 100) -> Solution:
    """See :func:`_force_inclination_solve`; with FORCE_STRENGTH_FLOOR the
    base shear strength is floored at zero."""
    prev = _FLOOR_FORCED[0]
    _FLOOR_FORCED[0] = FORCE_STRENGTH_FLOOR
    try:
        return _force_inclination_solve(sl, tan_incl, loads, circle, kh, distributed,
                                        f_seed, tol, max_iter)
    finally:
        _FLOOR_FORCED[0] = prev


def _force_inclination_solve(sl: SliceSet, tan_incl, loads=None, circle=None,
                             kh: float = 0.0, distributed=None, f_seed: float | None = None,
                             tol: float = 1e-10, max_iter: int = 100) -> Solution:
    """Factor of safety from horizontal force equilibrium alone, with the
    interslice shear X = tan(theta) E prescribed at every slice boundary (Corps
    of Engineers #1 / #2, Lowe-Karafiath: these methods differ only in theta;
    SLOPE/W "Stability Modeling", sec. 3.8-3.9).  Moment equilibrium is not
    satisfied.  ``tan_incl``: a scalar, or one value per slice for the force
    on its right-hand boundary (the march's convention).

    The same slice march as Morgenstern-Price, with lambda = 1 and f = tan
    theta; the root of the closing horizontal force E_n(F) = 0 is found by a
    scan around the seed (Janbu simplified) and Brent's method.  The same
    admissibility checks as Morgenstern-Price (denominator D >= MP_D_MIN;
    tensile N' reported as a warning).
    """
    if sl.envelope is not None:
        return _with_envelope(sl, lambda s_: force_inclination_solve(
            s_, tan_incl, loads, circle, kh, distributed, f_seed, tol, max_iter))
    arrays = _mp_slice_arrays(sl, loads=loads, circle=circle, kh=kh, distributed=distributed)
    n = arrays["cos_a"].size
    f = FORCE_LAMBDA_SIGN * np.broadcast_to(np.asarray(tan_incl, dtype=float), (n,)).copy()
    if f_seed is None or not np.isfinite(f_seed) or f_seed <= 0.05:
        f_seed = janbu_simplified(sl, loads=loads, circle=circle, kh=kh, distributed=distributed)

    def E(F):
        v = _E_of(arrays, float(F), 1.0, f)
        return float("nan") if v is None else float(v)

    if np.isfinite(f_seed) and f_seed > 0.05:
        grid = np.linspace(0.5 * f_seed, 2.0 * f_seed, 31)
    else:
        grid = np.linspace(0.3, 4.0, 75)
    roots = []
    prev = None
    for F in grid:
        e = E(F)
        if not np.isfinite(e):
            prev = None
            continue
        if prev is not None and prev[1] * e <= 0.0:
            def e_or_raise(F_):
                v = E(F_)
                if not np.isfinite(v):
                    raise ValueError("non-finite closure")
                return v
            try:
                r, rr = brentq(e_or_raise, prev[0], float(F), xtol=tol,
                               rtol=4 * np.finfo(float).eps, maxiter=max_iter,
                               full_output=True, disp=False)
                if rr.converged:
                    roots.append((float(r), rr.iterations))
            except (ValueError, RuntimeError):
                pass
        prev = (float(F), e)
    if not roots:
        return Solution.fail(SolveStatus.NO_ROOT_IN_RANGE)
    # the root nearest the seed (the continuation of Janbu's lambda = 0 state)
    root, it = min(roots, key=lambda t_: abs(t_[0] - f_seed))
    march = _march_flat(arrays, root, 1.0, f, want_normals=True)
    if march is None:
        return Solution.fail(SolveStatus.ADMISSIBILITY_UNCHECKED, it)
    ca, sa, t = arrays["cos_a"], arrays["sin_a"], arrays["t"]
    D = (ca + sa * t / root) + f * (ca * t / root - sa)
    if float(np.min(D)) < MP_D_MIN:
        return Solution.fail(SolveStatus.MP_DENOMINATOR, it)
    N_eff = np.asarray(march[2], dtype=float)
    scale = 1e-6 * max(1.0, float(np.sum(np.abs(arrays["W"]))))
    neg = np.nonzero(N_eff < -scale)[0]
    warnings: tuple[str, ...] = ()
    if neg.size:
        k = int(neg[np.argmin(N_eff[neg])])
        warnings = (f"tensile effective base normal on {neg.size} of {n} slices "
                    f"(most tensile: slice {k + 1}, N' = {N_eff[k]:.4g} kN/m)",)
    return Solution(root, SolveStatus.CONVERGED, it, warnings, normals=N_eff)
