"""Reinforcement elements and their contribution to limit equilibrium.

An element that crosses the trial slip surface mobilises a force on the sliding
mass, directed along the element toward its anchored end.  This module resolves
that force, once per trial circle, into a point load applied at the crossing
point; the existing solvers then carry it through vertical equilibrium (the
vertical component changes the slice weight and hence the base normal), through
the global horizontal balance (Janbu) and through the moment about the circle
centre (Bishop, Fellenius, Spencer, GLE).  For a circular surface that is exact:
the internal forces of the element cancel inside the mass, and only the part
beyond the slip surface acts.

Element kinds and their capacity, per metre of slope width
----------------------------------------------------------
``anchor``      grouted tieback:  min(tensile, plate, bond x bonded length)/spacing
``nail``        soil nail:        min(tensile, plate, bond x bonded length)/spacing
``geotextile``  sheet:            min(tensile, pullout, stripping) (Slide2 help,
                Geosynthetic; see ``_geosynthetic_options``)
``pile``        micro-pile:       lateral shear capacity / spacing, or
                the lateral pressure of the sliding soil from the pile top
                to the slip surface: equivalent fluid weight or Ito & Matsui
                (1975), divided by the spacing (``_pile_pressure_force``)

The capacity is always the *minimum* of the governing modes, which is what Slide
reports as the "applied force" in its support force diagram.

Provenance
----------
The element geometry and capacities are read from the published ``.slim`` model
files (sections ``anchors`` and ``anchor types``); see
:mod:`brink.slim`.  The mechanics here is the standard limit-equilibrium
treatment of reinforcement and is documented in the reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import Circle


@dataclass
class Support:
    """One reinforcement element."""

    head: tuple[float, float]
    tip: tuple[float, float]
    kind: str = "nail"          # anchor | nail | geotextile | pile
    tensile: float = 0.0        # kN (or kN/m for a sheet)
    plate: float = float("inf")
    bond: float = 0.0           # kN per m of bonded length
    #: grouted tieback: bonded length measured from the tip (Slide2 help,
    #: Grouted Tieback: "The bonded length is always measured from the END of
    #: the tieback"; maximum pullout = bond length x bond strength); inf = the
    #: whole element is bonded (nails)
    bond_length: float = float("inf")
    shear: float = 0.0          # kN/m, pile lateral shear
    #: micro-pile force direction code (``mpforcedirection``); only 0 is read
    #: (parallel to the slip surface, PILE_PARALLEL_TO_SURFACE)
    pile_direction: int = 0
    #: pile failure mode (Slide2 help, "Pile / Micro Pile"): "shear" (the
    #: shear capacity ``shear``), "efw" (equivalent fluid weight: pressure
    #: ``top_pressure`` at the pile top growing by ``efw`` per metre down to
    #: the slip surface) or "ito_matsui" (Ito & Matsui 1975, plastic
    #: deformation, with ``pile_diameter``); see brink.supportcap
    pile_mode: str = "shear"
    pile_diameter: float = 0.0
    efw: float = 0.0            # kN/m3 (kPa per m)
    top_pressure: float = 0.0   # kPa
    #: where a lateral-pressure pile force acts: "intersection" (the slip
    #: surface crossing) or "centroid" (of the pressure diagram)
    force_location: str = "intersection"
    spacing: float = 1.0        # out-of-plane spacing, m
    active: bool = False
    name: str = ""
    #: direction of the force on the sliding mass (Slide2 help, support
    #: "Force Orientation"): "parallel" to the element, or "bisector" of the
    #: parallel and the slip-surface tangent.  File codes (``fo_flag``): 1 =
    #: parallel (every model verified so far), 3 = bisector (read from the
    #: solved #087-1: Slide's forces lie within 0.2 deg of the bisector,
    #: 1 Dec 2026), 2 = "tangent" to the slip surface (the manual's tables
    #: 107.3 and 108.3 for models with fo_flag 2, 8 Dec 2026); other codes
    #: are not read (``orientation`` = "fo_flag N").
    orientation: str = "parallel"
    #: geosynthetic (Slide2 help, "Geosynthetic"): anchorage "none", "face"
    #: (the head, x1/y1, at the slope face), "embedded" (the tip) or "both";
    #: interface adhesion (kPa) and friction angle (deg) for pullout and
    #: stripping, tau = a + sigma_v' tan(delta); strip coverage in percent
    anchorage: str = "face"
    adhesion: float = 0.0
    interface_phi: float | None = None
    coverage: float = 100.0

    # -- geometry ---------------------------------------------------------
    @property
    def length(self) -> float:
        dx = self.tip[0] - self.head[0]
        dy = self.tip[1] - self.head[1]
        return float(np.hypot(dx, dy))

    def unit(self, onward: bool = True) -> tuple[float, float]:
        dx = self.tip[0] - self.head[0]
        dy = self.tip[1] - self.head[1]
        n = float(np.hypot(dx, dy)) or 1.0
        s = 1.0 if onward else -1.0
        return (s * dx / n, s * dy / n)


def _segment_crossing(surface, a, b) -> float | None:
    """Parameter t in (0, 1) where segment a->b crosses the slip surface.

    For a circle the analytic roots are used (lower branch only); for a
    polyline surface the exact piecewise-linear root (:func:`_polyline_crossing`);
    any other surface is sampled and the crossing refined by bisection.
    """
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if hasattr(surface, "xc"):
        fx, fy = ax - surface.xc, ay - surface.yc
        A = dx * dx + dy * dy
        B = 2.0 * (fx * dx + fy * dy)
        C = fx * fx + fy * fy - surface.R * surface.R
        disc = B * B - 4.0 * A * C
        if A <= 0.0 or disc < 0.0:
            return None
        sq = np.sqrt(disc)
        roots = [(-B - sq) / (2 * A), (-B + sq) / (2 * A)]
        for t in sorted(t for t in roots if 1e-9 < t < 1.0 - 1e-9):
            px, py = ax + t * dx, ay + t * dy
            if py <= float(surface.y_lower(np.array([px]))[0]) + 1e-6:
                return float(t)
        return None

    pts = getattr(surface, "points", None)
    if pts is not None:
        return _polyline_crossing(np.asarray(pts, dtype=float), ax, ay, dx, dy)
    return _segment_crossing_sampled(surface, a, b)


def _polyline_crossing(P: np.ndarray, ax: float, ay: float, dx: float,
                       dy: float) -> float | None:
    """Smallest t in [0, 1] with  y(t) = s(x(t))  for the segment
    (ax + t dx, ay + t dy) and the polyline surface s (held level beyond its
    ends, as ``PolylineSurface.y_lower`` does).

    f(t) = y(t) - s(x(t)) is piecewise linear in t, with breaks where x(t)
    passes a vertex of the surface, so the crossing is found exactly: f at the
    breaks, the first piece whose ends differ in sign (or whose start is zero),
    and the linear root on it.  (Until 30 Nov 2026 f was sampled at 401 points
    and the bracket bisected; same root to round-off, ~300x slower, and a
    pair of crossings closer than 1/400 of the element was missed.)
    """
    xs, ys = P[:, 0], P[:, 1]
    tb = [0.0, 1.0]
    if dx != 0.0:
        for xv in xs:
            t = (xv - ax) / dx
            if 0.0 < t < 1.0:
                tb.append(float(t))
    tb.sort()
    T = np.array(tb)
    X = ax + T * dx
    F = (ay + T * dy) - np.interp(np.clip(X, xs[0], xs[-1]), xs, ys)
    for k in range(len(T) - 1):
        f0, f1 = float(F[k]), float(F[k + 1])
        if f0 == 0.0:
            return float(T[k])
        if f0 * f1 < 0.0:
            return float(T[k] + (T[k + 1] - T[k]) * f0 / (f0 - f1))
    return None


def _segment_crossing_sampled(surface, a, b) -> float | None:
    """Sampled crossing for a surface given only by ``y_lower`` (kept as the
    independent check of :func:`_polyline_crossing` in the tests)."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay

    def f(t: float) -> float:
        px, py = ax + t * dx, ay + t * dy
        return py - float(surface.y_lower(np.array([px]))[0])

    n = 400
    prev_t, prev_f = 0.0, f(0.0)
    best = None
    for i in range(n + 1):
        t = i / n
        ft = f(t)
        if prev_f == 0.0 or prev_f * ft < 0.0:
            lo, hi = prev_t, t
            flo = prev_f
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fm = f(mid)
                if flo * fm <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fm
            cand = 0.5 * (lo + hi)
            if best is None:
                best = cand
        prev_t, prev_f = t, ft
    return best


@dataclass
class ResolvedSupport:
    name: str
    kind: str
    point: tuple[float, float]
    direction: tuple[float, float]
    force: float            # kN per m of slope width
    mode: str               # governing mode
    bonded_length: float = 0.0
    active: bool = False    # Slide "force application": active or passive
    #: the slip-surface crossing when the force acts elsewhere (a pile force
    #: at the centroid of its pressure diagram); None: ``point`` is the crossing
    crossing: tuple[float, float] | None = None


def _tangent_at(surface, p) -> np.ndarray:
    """Unit tangent to the slip surface at ``p``."""
    if hasattr(surface, "xc"):
        t = np.array([-(p[1] - surface.yc), (p[0] - surface.xc)])
    else:
        pts = surface.points
        x = np.clip(p[0], pts[0, 0], pts[-1, 0])
        i = int(np.searchsorted(pts[:, 0], x, side="right")) - 1
        i = min(max(i, 0), pts.shape[0] - 2)
        t = pts[i + 1] - pts[i]
    n = float(np.linalg.norm(t))
    return t / n if n else np.array([1.0, 0.0])


#: Observed rule (2 Dec 2026, user decision): a reinforcement force acts on
#: the sliding mass in the sense that RESISTS sliding.  Where the slip
#: surface crosses an element close to its anchored end (#091-2: the lowest
#: geosynthetic layers, crossed 0.2-0.8 m behind the wall face, the mass
#: holding the long back part), the force pointing towards the anchored part
#: would push the mass the way it slides.  Slide applies it the other way:
#: on that specified surface Slide's Bishop factor is 2.5163 with the two
#: layers and 2.4114 without them; with this rule we obtain 2.5162, with the
#: force towards the anchored part 2.3546.  Not documented in the Slide help
#: (question to Rocscience support, Q28).  Piles keep their axial rule.
#: Restricted to GEOTEXTILES (2 Dec 2026, after the full batch): the evidence
#: is geosynthetic layers only.  Applied to anchors it reversed the two
#: active anchors of #058-slope4 where a steep second run of a circle crosses
#: them (the anchors dip downward, so they have a component along the steep
#: slip direction): Bishop 1.097 on that circle against 1.4445 unreversed,
#: below Slide's published minimum 1.147.  Anchors, nails and piles keep the
#: sense given by their geometry (towards the part outside the mass).
RESIST_SLIDING = True
RESIST_SLIDING_KINDS = ("geotextile",)

#: Micro-piles (code ``mpforcedirection: 0``) act parallel to the slip
#: surface against sliding, as Slide's solved #049 shows (resolve); False:
#: along the pile axis, from the tip towards the head (until 3 Dec 2026).
#: Observed, not documented in the material available; adopted by the
#: project owner on 3 Dec 2026.
PILE_PARALLEL_TO_SURFACE = True


def _resisting_sense(surface, p, direction, slide_sign: float) -> np.ndarray:
    """Return ``direction`` or its reverse, whichever does not point in the
    sliding direction at ``p``: the slip-surface tangent there, taken in the
    sense of the motion (its horizontal part along ``slide_sign``; on a
    circle the rotation that moves the base towards ``slide_sign``)."""
    if hasattr(surface, "xc"):
        t = slide_sign * np.array([-(p[1] - surface.yc), p[0] - surface.xc])
    else:
        t = _tangent_at(surface, p)
        if abs(t[0]) > 1e-12:
            t = t * np.sign(t[0]) * slide_sign
        else:
            t = np.array([0.0, -1.0])     # vertical stretch: the mass moves down
    if float(np.dot(direction, t)) > 0.0:
        return -np.asarray(direction, float)
    return np.asarray(direction, float)


N_PILE_SEGMENTS = 50      # integration points of a pile's lateral pressure


def _vertical_effective_stress(ground, x: float, y: float) -> float:
    """Weight of the soil column above (x, y) plus water standing on the
    ground, less the pore pressure at (x, y); never negative (the same
    vertical stress as the geosynthetic interface, :func:`_interface_shear`)."""
    top = float(ground.y_top(np.array([x]))[0])
    sv = 0.0
    if top > y:
        nz = min(max(4, int(np.ceil((top - y) / 0.05))), 200)
        ys = y + (np.arange(nz) + 0.5) / nz * (top - y)
        sv = float(np.sum(ground.gamma_at(np.full(nz, x), ys)) * (top - y) / nz)
    yw = float(ground.y_water(np.array([x]))[0])
    if np.isfinite(yw) and yw > top:
        sv += ground.gamma_w * (yw - top)
    u = float(ground.pore_pressure_at(np.array([x]), np.array([y]))[0])
    return max(0.0, sv - max(u, 0.0))


def _pile_pressure_force(s: Support, ground, p) -> tuple[float, np.ndarray]:
    """Force per metre of slope width of a lateral-pressure pile ("efw" or
    "ito_matsui") crossed by the slip surface at ``p``, and the point where
    it acts.

    Slide2 help, "Pile / Micro Pile" (read 9 Dec 2026): the force is the
    pressure diagram integrated "from the top of the pile to the
    intersection with the slip surface"; it acts at the intersection or at
    the centroid of the pressure diagram (``force_location``).

    * EFW: P = c H + efw H^2/2, F = P / S (:func:`brink.supportcap.pile_efw_force`),
      H measured along the pile from its top (the higher end).
    * Ito & Matsui: p(z) of :func:`brink.supportcap.ito_matsui_p` with the
      out-of-plane spacing as D1 (help: "the D1 bolt spacing"), D2 = D1 - d,
      c and phi of the soil at each depth, the vertical effective stress for
      the paper's gamma z; integrated over the vertical thickness of the
      soil between the pile top (or the ground surface, if lower) and the
      crossing (midpoint rule, :data:`N_PILE_SEGMENTS`), divided by D1.
      Assumptions not stated in the help: vertical EFFECTIVE stress (as
      Slide's geosynthetics use), thickness measured vertically, force per
      metre = pile force / D1; to be confirmed against #106.
    """
    from .supportcap import ito_matsui_p, pile_efw_force

    if s.force_location not in ("intersection", "centroid"):
        raise ValueError(f"pile force location {s.force_location!r} not implemented")
    a = np.array(s.head, float)
    b = np.array(s.tip, float)
    top = a if a[1] >= b[1] else b
    p = np.asarray(p, float)
    L = float(np.linalg.norm(p - top))
    if L <= 0.0:
        return 0.0, p
    unit = (p - top) / L
    sp = s.spacing if s.spacing > 0 else 1.0
    if s.pile_mode == "efw":
        F, zc = pile_efw_force(L, s.top_pressure, s.efw, sp)
        at = top + zc * unit if s.force_location == "centroid" else p
        return F, at
    if ground is None:
        raise ValueError("an Ito-Matsui pile needs the ground model (soil strength, stress)")
    D1, D2 = sp, sp - s.pile_diameter
    t = (np.arange(N_PILE_SEGMENTS) + 0.5) / N_PILE_SEGMENTS
    pts = top + (t * L)[:, None] * unit
    dz = abs(float(p[1] - top[1])) / N_PILE_SEGMENTS
    pk = np.zeros(N_PILE_SEGMENTS)
    for k, (x, y) in enumerate(pts):
        if y >= float(ground.y_top(np.array([x]))[0]):
            continue                      # pile standing above the ground
        c, tphi = ground.strength_at(np.array([x]), np.array([y]))
        phi = float(np.degrees(np.arctan(float(tphi[0]))))
        pk[k] = ito_matsui_p(float(c[0]), phi, _vertical_effective_stress(ground, x, y), D1, D2)
    P = float(np.sum(pk)) * dz
    if P <= 0.0:
        return 0.0, p
    if s.force_location == "centroid":
        return P / D1, top + float(np.sum(pk * t * L) / np.sum(pk)) * unit
    return P / D1, p


def resolve(supports: list[Support], surface, ground=None) -> list[ResolvedSupport]:
    """Resolve every element that crosses ``surface`` into a force on the mass.

    ``surface`` may be a :class:`Circle` (moment about the centre is used to
    decide which sense resists sliding) or a general polyline surface, in which
    case ``ground`` is used to decide whether an element end lies inside the
    sliding mass and the resisting sense follows the slope's facing.
    """
    out: list[ResolvedSupport] = []
    circle = surface if hasattr(surface, "xc") else None
    o = np.array([circle.xc, circle.yc]) if circle is not None else None

    def inside(pt) -> bool:
        x, y = float(pt[0]), float(pt[1])
        if ground is not None:
            # The head of a nail often sits exactly on a vertical wall face, where
            # y_top returns the elevation on the *near* side of the step (the bench
            # in front).  Take the highest ground within a hair of x so that a point
            # on the retained side is not mistaken for one standing in the air.
            dx = 1e-6 * max(1.0, abs(x) + 1.0)
            g_hi = max(float(ground.y_top(np.array([x - dx]))[0]),
                       float(ground.y_top(np.array([x + dx]))[0]),
                       float(ground.y_top(np.array([x]))[0]))
            # A plate or nail head sitting on the surface is part of the mass;
            # only a point clearly above the ground is outside it.
            if y > g_hi + 1e-6 * max(1.0, abs(g_hi)):
                return False
            return y > float(surface.y_lower(np.array([x]))[0]) + 1e-9
        return float(np.linalg.norm(np.array([x, y]) - o)) < circle.R
    for s in supports or []:
        t = _segment_crossing(surface, s.head, s.tip)
        if t is None:
            continue
        a = np.array(s.head, float)
        b = np.array(s.tip, float)
        p = a + t * (b - a)
        inside_head = inside(a)
        inside_tip = inside(b)
        if inside_head and not inside_tip:
            direction = (b - a) / np.linalg.norm(b - a)
            bonded = float(np.linalg.norm(b - p))
        elif inside_tip and not inside_head:
            direction = (a - b) / np.linalg.norm(a - b)
            bonded = float(np.linalg.norm(a - p))
        else:
            # the whole element sits on one side of the surface: it mobilises
            # nothing (both inside = no anchorage, both outside = no crossing)
            continue
        if s.orientation == "bisector":
            # bisector of the element direction and the slip-surface tangent
            # taken in the sense that has a positive component along it
            tg = _tangent_at(surface, p)
            if float(tg @ direction) < 0.0:
                tg = -tg
            bis = direction + tg
            direction = bis / float(np.linalg.norm(bis))
        elif s.orientation == "tangent":
            # tangent to the slip surface at the crossing (Slide2 help, Force
            # Orientation; fo_flag 2, named "Tangent to Slip Surface" by the
            # manual for #107/#108, 8 Dec 2026), in the sense with a positive
            # component along the element's pull
            tg = _tangent_at(surface, p)
            direction = tg if float(tg @ direction) >= 0.0 else -tg
        elif s.orientation != "parallel":
            raise ValueError(f"support force orientation {s.orientation!r} not implemented")
        if RESIST_SLIDING and ground is not None and s.kind in RESIST_SLIDING_KINDS:
            direction = _resisting_sense(surface, p, direction, ground.slide_sign)

        if s.kind == "pile":
            # Until 3 Dec 2026 a pile's capacity was applied along the element,
            # from the tip towards the head.  The comment here claimed that this
            # reproduced #54's published 1.193; that held only while passive
            # supports were applied as active ones (withdrawn 27 Nov 2026), and
            # with the declared passive pile the axial sense gives 1.1621.
            # Slide's solved #049 shows the force parallel to the slip surface
            # (below); with it #54 gives Bishop 1.1932 against the published
            # 1.193 (an independent check: #54 was not used to find the rule).
            ax_dir = np.array(s.head, float) - np.array(s.tip, float)
            nrm = float(np.linalg.norm(ax_dir))
            ax_dir = ax_dir / nrm if nrm else np.array([0.0, 1.0])
            if PILE_PARALLEL_TO_SURFACE and s.pile_direction != 0:
                raise ValueError(f"micro-pile force direction code {s.pile_direction} "
                                 "not implemented")
            if PILE_PARALLEL_TO_SURFACE and ground is not None:
                # Observed rule (adopted by the project owner, 3 Dec 2026):
                # micro-pile code ``mpforcedirection: 0`` acts parallel to the
                # slip surface, against sliding.  Slide's solved #049 prints
                # the pile force (4356.82, 3978.46) = 5900 along the surface
                # tangent at the crossing (42.4 deg); with it Janbu simplified
                # 1.44587 / corrected 1.47914 against Slide's 1.44589 / 1.47917
                # (along the pile: 1.3855 / 1.4174).
                tg = _tangent_at(surface, p)
                if float(tg[0]) * ground.slide_sign > 0.0:
                    tg = -tg                    # against the sliding sense
                ax_dir = tg / float(np.linalg.norm(tg))
            # shear: F = P / S (Slide2 help, "Pile / Micro Pile"; until
            # 9 Dec 2026 P alone: the two verified shear-pile files, #049
            # and #054, have S = 1)
            sp_pile = s.spacing if s.spacing > 0 else 1.0
            force, mode, at = float(s.shear) / sp_pile, "pile shear", p
            if s.pile_mode in ("efw", "ito_matsui"):
                force, at = _pile_pressure_force(s, ground, p)
                mode = f"pile {s.pile_mode}"
            elif s.pile_mode != "shear":
                raise ValueError(f"pile failure mode {s.pile_mode!r} not implemented")
            if force <= 0.0:
                continue
            out.append(ResolvedSupport(
                name=s.name, kind="pile", point=(float(at[0]), float(at[1])),
                direction=(float(ax_dir[0]), float(ax_dir[1])),
                force=force, mode=mode,
                bonded_length=float(bonded), active=s.active,
                crossing=None if at is p else (float(p[0]), float(p[1]))))
            continue

        sp = s.spacing if s.spacing > 0 else 1.0
        options = {}
        if s.kind == "geotextile":
            options = _geosynthetic_options(s, ground, a, b, p, inside_head)
        else:
            options["tensile"] = s.tensile / sp
            if np.isfinite(s.plate):
                options["plate"] = s.plate / sp
            if s.bond > 0.0:
                # only the bonded zone beyond the slip surface anchors the
                # element: for a tieback, its bond length from the tip
                # (1 Dec 2026; until then the whole length beyond the surface)
                anchored = bonded
                if np.isfinite(s.bond_length) and inside_head:
                    anchored = min(bonded, s.bond_length)
                elif np.isfinite(s.bond_length):
                    # tip inside the mass: the bond zone beyond the surface is
                    # what remains of it past the crossing
                    anchored = max(0.0, s.bond_length - float(np.linalg.norm(b - p)))
                if anchored <= 0.0:
                    continue          # no bonded length beyond the surface
                options["pullout"] = s.bond * anchored / sp
        options = {k: v for k, v in options.items() if v > 0.0}
        if not options:
            continue
        mode = min(options, key=options.get)
        force = options[mode]
        out.append(ResolvedSupport(
            name=s.name, kind=s.kind, point=(float(p[0]), float(p[1])),
            direction=(float(direction[0]), float(direction[1])),
            force=float(force), mode=mode, bonded_length=float(bonded),
            active=s.active))
    return out


def as_point_loads(resolved: list[ResolvedSupport]):
    """Convert resolved forces to the solver's ``PointLoad`` list."""
    from .lem import PointLoad
    return [PointLoad(fx=r.force * r.direction[0],
                      fy=r.force * r.direction[1],
                      x=r.point[0], y=r.point[1]) for r in resolved]


def apply_supports(sl, resolved: list[ResolvedSupport], surface, slide_sign: float):
    """Put resolved support forces into a slice set, by force-application type.

    Returns ``(slice_set, point_loads)``.  The two types follow the definitions
    in the Slide user's guide (support tutorial, "Active vs. Passive Support"),
    with T_N and T_S the components of the support force normal and tangential
    to the slip surface at the crossing::

        active:   F = (resisting + T_N tan(phi)) / (driving - T_S)
        passive:  F = (resisting + T_N tan(phi) + T_S) / driving

    * **Active** -- the whole force is an external force on the slice whose base
      it crosses (the point-load path every solver already carries).
    * **Passive** -- only the normal part ``T_N n`` is an external force (it
      raises the base normal and hence the friction); the tangential part
      ``T_S`` is added to that slice's base shear *resistance*
      (``SliceSet.shear_extra``) and is therefore mobilised with ``1/F`` exactly
      like cohesion, in every method.  On a circle ``T_N`` passes through the
      centre and has no moment; ``T_S`` has moment ``R T_S / F``.

    The sliding sense along the surface is the one whose horizontal component
    points down-slope (``slide_sign``).  ``T_S`` is positive when the support
    opposes sliding; a support that aids sliding gives a negative ``T_S``.
    """
    from dataclasses import replace

    from .lem import PointLoad

    if not resolved:
        return sl, []
    loads = []
    extra = np.zeros(sl.n_slices)
    edges = np.empty(sl.n_slices + 1)
    edges[0] = sl.x_mid[0] - 0.5 * sl.b[0]
    edges[1:] = sl.x_mid + 0.5 * sl.b
    any_passive = False
    full = []
    for r in resolved:
        fvec = r.force * np.array(r.direction, float)
        if r.active:
            loads.append(PointLoad(fx=float(fvec[0]), fy=float(fvec[1]),
                                   x=r.point[0], y=r.point[1], role="support"))
            continue
        # tangent and base-shear slice at the slip-surface crossing; the
        # normal part acts where the force acts (a pile's pressure centroid)
        cross = r.crossing if r.crossing is not None else r.point
        t = _tangent_at(surface, cross)
        if t[0] * slide_sign < 0.0:
            t = -t                              # unit vector in the sliding sense
        t_s = -float(fvec @ t)                  # > 0 when the support resists
        f_n = fvec + t_s * t                    # the normal part, T_N n
        loads.append(PointLoad(fx=float(f_n[0]), fy=float(f_n[1]),
                               x=r.point[0], y=r.point[1], role="support_normal"))
        i = int(np.searchsorted(edges, cross[0], side="right")) - 1
        extra[min(max(i, 0), sl.n_slices - 1)] += t_s
        full.append(PointLoad(fx=float(fvec[0]), fy=float(fvec[1]),
                              x=r.point[0], y=r.point[1], role="passive"))
        any_passive = True
    if any_passive:
        # T_N load + T_S shear: the decomposition kept by Spencer and GLE.
        # Bishop, Ordinary and Janbu use the full vectors instead, with the
        # support's driving term moved to the resisting side, as Slide does
        # (lem._passive_form; 1 Dec 2026, #085 exact, #031-1).
        prev = sl.shear_extra if sl.shear_extra is not None else 0.0
        prev_p = sl.passive_shear if sl.passive_shear is not None else 0.0
        sl = replace(sl, shear_extra=prev + extra, passive_shear=prev_p + extra,
                     passive=tuple(sl.passive or ()) + tuple(full))
    return sl, loads


N_GEO_SEGMENTS = 50       # Slide2 help, Geosynthetic: "divided into 50 segments"


def _interface_shear(s: Support, ground) -> np.ndarray:
    """tau = a + sigma_v' tan(delta) at the midpoints of the element's 50
    segments, cached on the element (it does not depend on the slip surface).
    sigma_v' is the vertical effective stress: the weight of the soil column
    above the point (plus water standing on the ground) less the pore
    pressure; never negative."""
    key = id(ground)
    cache = getattr(s, "_tau_cache", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    a = np.array(s.head, float)
    b = np.array(s.tip, float)
    t = (np.arange(N_GEO_SEGMENTS) + 0.5) / N_GEO_SEGMENTS
    pts = a + t[:, None] * (b - a)
    tau = np.empty(N_GEO_SEGMENTS)
    tan_d = np.tan(np.radians(s.interface_phi or 0.0))
    for k, (x, y) in enumerate(pts):
        top = float(ground.y_top(np.array([x]))[0])
        sv = 0.0
        if top > y:
            nz = max(4, int(np.ceil((top - y) / 0.05)))
            nz = min(nz, 200)
            ys = y + (np.arange(nz) + 0.5) / nz * (top - y)
            sv = float(np.sum(ground.gamma_at(np.full(nz, x), ys)) * (top - y) / nz)
        yw = float(ground.y_water(np.array([x]))[0])
        if np.isfinite(yw) and yw > top:
            sv += ground.gamma_w * (yw - top)
        u = float(ground.pore_pressure_at(np.array([x]), np.array([y]))[0])
        tau[k] = s.adhesion + max(0.0, sv - max(u, 0.0)) * tan_d
    object.__setattr__(s, "_tau_cache", (key, tau))
    return tau


def _geosynthetic_options(s: Support, ground, a, b, p, inside_head: bool) -> dict:
    """Capacities of a geosynthetic at the crossing point p (Slide2 help,
    "Geosynthetic", read 1 Dec 2026): the applied force is "the minimum of
    the Tensile, Pullout (if applicable), and Stripping forces".

    * tensile  F2 = T A / 100;
    * pullout  F1 = 2 A / 100 * integral of tau over the length beyond the
      slip surface (both faces of the sheet); possible only if the embedded
      end is not anchored;
    * stripping: the sheet pulls out of the sliding mass: the connection
      strength at an anchored slope-face end plus 2 A / 100 * integral of tau
      over the length inside the mass.  The help gives this equation only as
      an image; the reading is confirmed by Slide's own output for #087-1
      (layer 1: connection 40 + 2 x 3.22 m x 2.91 kPa = 58.76, Slide 58.78;
      pullout 2 x 3.08 x 2.91 = 17.93, Slide 17.93).
    """
    if s.anchorage not in ("none", "face", "embedded", "both"):
        raise ValueError(f"geosynthetic {s.anchorage!r} not implemented")
    A = s.coverage / 100.0
    opts = {"tensile": s.tensile * A}
    if ground is None or s.interface_phi is None:
        if np.isfinite(s.plate):
            opts["connection"] = s.plate
        return opts
    tau = _interface_shear(s, ground)
    L = float(np.linalg.norm(b - a))
    tp = float(np.linalg.norm(p - a)) / L if L > 0 else 0.0     # crossing, 0 = head
    edges = np.linspace(0.0, 1.0, N_GEO_SEGMENTS + 1)
    seg_head = np.clip(tp - edges[:-1], 0.0, 1.0 / N_GEO_SEGMENTS)   # part on the head side
    head_side = 2.0 * A * L * float(np.sum(tau * seg_head))
    tail_side = 2.0 * A * L * float(np.sum(tau)) / N_GEO_SEGMENTS - head_side
    head_anch = s.anchorage in ("face", "both")
    tip_anch = s.anchorage in ("embedded", "both")
    conn = s.plate * A if np.isfinite(s.plate) else float("inf")
    if inside_head:      # head in the sliding mass, tip beyond the surface
        inside, outside, in_anch, out_anch = head_side, tail_side, head_anch, tip_anch
        in_conn = conn if s.anchorage in ("face", "both") else 0.0
    else:
        inside, outside, in_anch, out_anch = tail_side, head_side, tip_anch, head_anch
        in_conn = float("inf") if tip_anch else 0.0
    if not out_anch:
        opts["pullout"] = outside
    opts["stripping"] = in_conn + inside
    return opts
