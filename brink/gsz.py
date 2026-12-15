"""Reader for GeoStudio project files (``.gsz``), SLOPE/W analyses only.

Interoperability only: this module turns a SLOPE/W analysis into a model in
brink's own input format (:mod:`brink.model`).  The native format stays
brink's; a ``.gsz`` file is never written.

A ``.gsz`` file is a ZIP archive (read 15 Dec 2026 from the GeoStudio 2023.1
example files): a project description ``<title>.xml`` at the top level and,
for each solved analysis, a folder ``<analysis name>/001/`` with the results
as CSV tables:

* ``slip_surface.csv``: one row per trial slip surface (``SlipNum``,
  ``SlipFOS``, centre, radius, ``LambdaX``);
* ``column_<n>.csv`` and ``intercolumn_<n>.csv``: slices and interslice
  forces of slip surface ``n``; stored for the critical surface (and the
  surfaces the user asked to keep);
* ``lambdafos_<n>.csv``: the factors of safety from moment and from force
  equilibrium against lambda (GeoStudio's equilibrium curves).

Observed conventions of the XML (not documented by the vendor; recorded
here so that each one can be checked):

* attributes that are zero are left out (``<Point ID="1" X="0" />`` has no
  ``Y``; the empty element ``<LambdaValues_ />`` is 0);
* the ``DataPoints`` of an analysis are addressed by their position
  (1-based); their ``Number`` attributes are not reliable (the hand
  calculation file numbers them 1..8, 11, 11, 11 while its slip-surface grid
  refers to points 9 and 10);
* a region's material is given per analysis in ``Contexts``
  (``GeometryUsesMaterial ID="Regions-<region id>" Entry="<material id>"``).

Provenance and licensing
------------------------
The ``.gsz`` files are Seequent's material and are *not* redistributed with
this project.  They are read at run time from a user-supplied directory; the
parser is a clean-room implementation from the observed file format.  Only
the derived numerical inputs and GeoStudio's computed results (cited by file
and analysis name) enter brink's verification records.

Scope
-----
Everything a SLOPE/W analysis contains that brink's input format cannot
express is collected as a reason in :class:`UnsupportedGsz`; such an
analysis is not converted at all, rather than converted with a feature
silently dropped.  The analysis surface of the converted model is GeoStudio's
critical slip surface (from its slice table), so that the comparison isolates
the factor-of-safety calculation from the search.
"""
from __future__ import annotations

import csv
import io
import math
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

#: SLOPE/W method name -> brink method.  SLOPE/W's Morgenstern-Price uses a
#: half-sine interslice function by default, which is brink's 'gle'; the
#: function actually used is checked against GeoStudio's interslice forces
#: by :func:`interslice_function_check`.
METHODS = {"Ordinary": "ordinary", "Bishop": "bishop", "Spencer": "spencer",
           "Morgenstern-Price": "gle"}

#: slices per slip surface when the file does not say (SLOPE/W's default)
DEFAULT_SLICES = 30


class UnsupportedGsz(RuntimeError):
    """The analysis uses features brink's input format cannot express."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


@dataclass
class CriticalSlip:
    """GeoStudio's critical slip surface of one analysis and its results."""
    number: int
    fos: float
    center: tuple[float, float]
    radius: float
    lam: float | None
    base: list[tuple[float, float]]      # slice-base points, left to right
    circular: bool                       # every base point on the circle
    lambda_fos: list[dict] = field(default_factory=list)   # LambdaX, FOSByMoment, FOSByForce
    interslice: list[dict] = field(default_factory=list)
    columns: list[dict] = field(default_factory=list)      # GeoStudio's slice table
    truncated: bool = False              # circle whose mass SLOPE/W ends early (to_model)


@dataclass
class GszAnalysis:
    id: int
    name: str
    kind: str
    method: str
    parent_id: int | None
    geometry_id: int
    xml: ET.Element                      # the whole project, for lookups
    stability: ET.Element | None         # this analysis' StabilityItem/Entry
    water: ET.Element | None             # this analysis' WaterItem/Entry
    critical: CriticalSlip | None = None
    siblings: list = field(default_factory=list, repr=False)   # all analyses of the file


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _num(v, default=0.0) -> float:
    """A number from an attribute or element text; missing or empty is 0."""
    if v is None:
        return default
    v = v.strip() if isinstance(v, str) else v
    return default if v == "" else float(v)


def _csv(z: zipfile.ZipFile, name: str) -> list[dict]:
    if name not in z.namelist():
        return []
    return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8", "replace"))))


def _by_analysis(root: ET.Element, items: str, item: str, aid: int) -> ET.Element | None:
    sec = root.find(items)
    if sec is None:
        return None
    for it in sec.findall(item):
        if int(it.findtext("AnalysisID", "0")) == aid:
            return it.find("Entry")
    return None


def _critical(z: zipfile.ZipFile, name: str) -> CriticalSlip | None:
    """The critical slip surface: the lowest factor of safety among the
    surfaces whose slice table is stored."""
    rows = _csv(z, f"{name}/001/slip_surface.csv")
    stored = {int(n.rsplit("_", 1)[1][:-4]) for n in z.namelist()
              if n.startswith(f"{name}/001/column_") and n.endswith(".csv")}
    cand = [r for r in rows if r.get("SlipFOS") and int(r["SlipNum"]) in stored]
    if not cand:
        return None
    r = min(cand, key=lambda r: float(r["SlipFOS"]))
    n = int(r["SlipNum"])
    cols = _csv(z, f"{name}/001/column_{n}.csv")
    # every slice's two base corners, sorted by x (SLOPE/W lists the slices
    # from right to left when the mass slides to the left)
    pts = {}
    for c in cols:
        for xk, yk in (("XLeft", "YBackBotLeft"), ("XRight", "YBackBotRight")):
            pts.setdefault(round(float(c[xk]), 9), (float(c[xk]), float(c[yk])))
    base = [pts[k] for k in sorted(pts)]
    xc, yc, R = float(r["SlipCenterX"]), float(r["SlipCenterY"]), float(r["SlipRadiusX"])
    circ = R > 0 and all(abs(math.hypot(x - xc, y - yc) - R) <= 1e-6 * max(1.0, R)
                         for x, y in base)
    lam = r.get("LambdaX")
    lf = [{k: (float(v) if v not in ("", None) else None) for k, v in row.items()}
          for row in _csv(z, f"{name}/001/lambdafos_{n}.csv")]
    ic = [{k: (float(v) if v not in ("", None) else None) for k, v in row.items()}
          for row in _csv(z, f"{name}/001/intercolumn_{n}.csv")]
    cl = [{k: (float(v) if v not in ("", None) else None) for k, v in row.items()} for row in cols]
    return CriticalSlip(n, float(r["SlipFOS"]), (xc, yc), R,
                        float(lam) if lam not in ("", None) else None, base, circ, lf, ic, cl)


def input_check(model: dict, c: CriticalSlip) -> dict:
    """Compare the converted model with GeoStudio's own slice table on its
    critical surface: the ground level above each slice and the pore pressure
    at the middle of each slice base (GeoStudio's negative pore pressures
    above the water table count as zero: brink has no suction strength, and
    a material with suction strength is not converted).  Large differences
    mean the file was read wrongly; they are reported, not corrected."""
    import numpy as np
    from .model import load
    g = load(model).ground
    X = np.array([r["X"] for r in c.columns])
    Y = np.array([r["Y"] for r in c.columns])
    gs = np.array([r["GroundSurfaceY"] for r in c.columns])
    u_gs = np.maximum(np.array([r["PoreWaterPressure"] or 0.0 for r in c.columns]), 0.0)
    u_b = g.pore_pressure_at(X, Y)
    ys = np.asarray(g.y_top(X), dtype=float)
    suc = max(abs(r.get("SuctionStrength") or 0.0) for r in c.columns)
    # surcharge force on each of GeoStudio's slices: brink's distributed
    # loads integrated over the slice (magnitudes: GeoStudio reports x in the
    # direction of sliding).  Only with a surcharge: GeoStudio also reports
    # the weight of ponded water as a surcharge force ('Material Model Mohr
    # Coulomb' 1 and 3), which brink applies as ponded water, not as a load.
    from .model import build_loads
    dl = build_loads(model)
    sur = 0.0
    if dl:
        for r in c.columns:
            a, b = sorted((r["XLeft"], r["XRight"]))
            fx = fy = 0.0
            for d_ in dl:
                lo, hi = max(a, d_.x_lo), min(b, d_.x_hi)
                if hi - lo > 1e-12:
                    F = float(d_.intensity(np.array([0.5 * (lo + hi)]))[0]) * (hi - lo)
                    ux, uy = d_.unit()
                    fx, fy = fx + F * ux, fy + F * uy
            sur = max(sur, abs(abs(fy) - abs(r.get("SurchargeForceY") or 0.0)),
                      abs(abs(fx) - abs(r.get("SurchargeForceX") or 0.0)))
    return {"max_surcharge_force_diff_kn_per_m": float(sur),
            "max_suction_strength_kpa": float(suc),
            "max_pore_pressure_diff_kpa": float(np.max(np.abs(u_b - u_gs))),
            "max_pore_pressure_kpa": float(np.max(u_gs)),
            "max_ground_diff_m": float(np.max(np.abs(ys - gs)))}


def read(path: str) -> tuple[str, list[GszAnalysis]]:
    """``(title, analyses)`` of a ``.gsz`` file; the critical slip of every
    solved SLOPE/W analysis is attached."""
    with zipfile.ZipFile(path) as z:
        top = [n for n in z.namelist() if n.endswith(".xml") and "/" not in n]
        if len(top) != 1:
            raise ValueError(f"{path}: expected one project XML at the top level, found {top}")
        root = ET.fromstring(z.read(top[0]))
        out = []
        for a in root.find("Analyses"):
            aid = int(a.findtext("ID"))
            pid = a.findtext("ParentID")
            an = GszAnalysis(
                id=aid, name=a.findtext("Name", ""), kind=a.findtext("Kind", ""),
                method=a.findtext("Method", ""),
                parent_id=int(pid) if pid not in (None, "") else None,
                geometry_id=int(a.findtext("GeometryId", "1")), xml=root,
                stability=_by_analysis(root, "StabilityItems", "StabilityItem", aid),
                water=_by_analysis(root, "WaterItems", "WaterItem", aid))
            if an.kind == "SLOPE/W":
                an.critical = _critical(z, an.name)
            out.append(an)
    for an in out:
        an.siblings = out
    return top[0][:-4], out


# ---------------------------------------------------------------------------
# conversion to brink's input format
# ---------------------------------------------------------------------------
def _geometry(an: GszAnalysis):
    geos = an.xml.find("Geometries").findall("Geometry")
    g = geos[an.geometry_id - 1]
    pts = {int(p.get("ID")): (_num(p.get("X")), _num(p.get("Y"))) for p in g.find("Points")}
    regions = {int(r.findtext("ID")): [int(i) for i in r.findtext("PointIDs").split(",")]
               for r in g.find("Regions")}
    return pts, regions


def _region_materials(an: GszAnalysis) -> dict[int, int]:
    for c in an.xml.find("Contexts"):
        if int(c.findtext("AnalysisID", "0")) == an.id:
            out = {}
            gm = c.find("GeometryUsesMaterials")
            for u in (gm if gm is not None else []):
                rid = u.get("ID", "")
                if rid.startswith("Regions-") and u.get("Entry") not in (None, "", "0"):
                    out[int(rid.split("-", 1)[1])] = int(u.get("Entry"))
            return out
    return {}


def _upper_envelope(polys: list[list[tuple[float, float]]]) -> list[list[float]]:
    """Ground surface: the highest edge of the material regions on every
    interval between vertex abscissae; a vertical step becomes two points
    1e-6 m apart (brink's convention for a vertical face)."""
    edges = []
    for P in polys:
        for i in range(len(P)):
            (x1, y1), (x2, y2) = P[i], P[(i + 1) % len(P)]
            if x1 != x2:
                edges.append((min(x1, x2), max(x1, x2),
                              (y1, y2) if x1 < x2 else (y2, y1)))
    xs = sorted({x for P in polys for x, _ in P})
    segs = []
    for a, b in zip(xs[:-1], xs[1:]):
        best = None
        for lo, hi, (ylo, yhi) in edges:
            if lo <= a + 1e-12 and hi >= b - 1e-12:
                ya = ylo + (yhi - ylo) * (a - lo) / (hi - lo)
                yb = ylo + (yhi - ylo) * (b - lo) / (hi - lo)
                if best is None or ya + yb > best[0] + best[1]:
                    best = (ya, yb)
        if best is None:
            raise UnsupportedGsz([f"the regions leave a gap between x = {a:g} and {b:g} m"])
        segs.append((a, b, *best))
    surf = [[segs[0][0], segs[0][2]]]
    for a, b, ya, yb in segs:
        if abs(ya - surf[-1][1]) > 1e-9:          # vertical step at x = a
            surf.append([a + 1e-6, ya])
        surf.append([b, yb])
    # drop collinear interior points
    out = [surf[0]]
    for p, q in zip(surf[1:-1], surf[2:]):
        o = out[-1]
        if abs((p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])) > 1e-9:
            out.append(p)
    out.append(surf[-1])
    return out


def _material(m: ET.Element, reasons: list[str]) -> dict | None:
    name = m.findtext("Name")
    model = m.findtext("SlopeModel")
    s = m.find("StressStrain")
    if model == "MohrCoulomb":
        out = {"unit_weight": _num(s.findtext("UnitWeight")),
               "cohesion": _num(s.findtext("CohesionPrime")),
               "friction_angle": _num(s.findtext("PhiPrime"))}
    elif model == "UndrainedPhiZero":
        # undrained strength: <Cohesion> (the file also keeps the effective
        # parameters of the material, which this model does not use)
        out = {"unit_weight": _num(s.findtext("UnitWeight")),
               "cohesion": _num(s.findtext("Cohesion")), "friction_angle": 0.0}
    else:
        reasons.append(f"material '{name}': strength model {model} is not available")
        return None
    for tag, what in (("SlopeUseUnitWeightAboveWT", "a separate unit weight above the water table"),
                      ("WeightFnNum", "a unit weight function"),
                      ("CohesionSpatialFnNum", "a spatial cohesion function"),
                      ("PoreAirPressure", "pore-air pressure")):
        if s.find(tag) is not None and (s.findtext(tag) or "").strip() not in ("", "false", "0"):
            reasons.append(f"material '{name}': {what} is not available")
    if out["unit_weight"] <= 0:
        reasons.append(f"material '{name}': no unit weight")
    return out


def _datapoints(entry: ET.Element) -> list[tuple[float, float]]:
    dp = entry.find("DataPoints")
    return [] if dp is None else [(_num(p.get("X")), _num(p.get("Y"))) for p in dp]


def _point_load(lp: ET.Element, dps) -> dict:
    """A SLOPE/W point load (``LineLoadPoint``: a force per metre at a data
    point).  Its ``Direction`` (degrees, absent: 0) is read as the direction
    the load comes from, counter-clockwise from +x, so that the force points
    the opposite way: 90 pushes down, 0 pushes toward -x.  Evidence: the
    slice table of 'Basic Probabilistic Stability Analysis' 3 gives
    PointForceY = +100 (downward positive) for Direction 90.  In 'Active and
    Passive Earth Pressures' the load (no Direction) holds the active wedge
    (which slides toward +x) and pushes the passive wedge toward -x (its
    DirectionOfSlip is RightToLeft); brink matches GeoStudio's active factor
    of safety only with the force toward -x (1.0062 against 1.0068; toward
    +x Spencer and GLE have no solution).  brink's direction is the
    one the force points to: 180 + Direction."""
    x, y = dps[int(lp.findtext("ID")) - 1]
    ll = lp.find("LineLoad")
    theta = _num(ll.get("Direction"))
    return {"type": "point", "point": [x, y], "magnitude": _num(ll.get("Value")),
            "direction": (180.0 + theta) % 360.0}


def _reinforcement(an: GszAnalysis, e: ET.Element, dps, ground, reasons: list[str]) -> list[dict]:
    """SLOPE/W anchors as brink anchors (format 0.6), where they mean the same.

    A SLOPE/W anchor (``Reinforcement`` without ``Type``) with ``ForceDistribution``
    Concentrated and not ``FofSDependent`` is a force on the slice its line
    crosses, along the anchor: brink's active anchor.  Its capacity per metre
    is min(TensileCapacity / ReinforcementForceReductionFactor, PulloutResistance
    x pi x BondDiameter x bonded length / PulloutReductionFactor) / Spacing
    ('Reinforcement with Anchors' 2: 300 x pi x 0.31831 x 3 / 1.5 / 2 = 300 kN/m,
    as in its slice table), the bonded length measured from the tip
    (BondLength).  Not converted (refused): the default distribution of the
    force over the slices, F-dependent forces, shear force, nails and
    geosynthetics.  The line's end on the ground is the head."""
    import numpy as np
    rl = e.find("ReinforcementLines")
    if rl is None or not len(rl):
        return []
    rs = an.xml.find("Reinforcements")
    defs = {int(r.findtext("ID")): r for r in (rs if rs is not None else [])}
    G = np.asarray(ground, float)
    out = []
    for k, line in enumerate(rl, 1):
        r = defs.get(int(line.get("Reinforcement", "0")))
        if r is None:
            reasons.append(f"reinforcement line {k}: its reinforcement is not defined")
            continue
        typ = (r.findtext("Type") or "Anchor").strip()
        name = r.findtext("Name") or f"anchor {k}"
        bad = []
        if typ != "Anchor":
            bad.append(f"type {typ}")
        if (r.findtext("ForceDistribution") or "Distributed").strip() != "Concentrated":
            bad.append("force distributed over the slices")
        if (r.findtext("FofSDependent") or "").strip() == "true":
            bad.append("force dependent on the factor of safety")
        if _num(r.findtext("ShearForce")):
            bad.append("shear force")
        if (r.findtext("Anchorage") or "true").strip() == "false":
            bad.append("no anchorage at the face")
        if bad:
            reasons.append(f"reinforcement '{name}': {', '.join(bad)} not available")
            continue
        p1 = dps[int(line.get("Point1Id")) - 1]
        p2 = dps[int(line.get("Point2Id")) - 1]

        def gap(p):           # distance from the ground surface polyline
            return min(math.hypot(*_closest(p, G[i], G[i + 1])) for i in range(len(G) - 1))
        head, tip = (p1, p2) if gap(p1) <= gap(p2) else (p2, p1)
        if gap(head) > 0.05:
            reasons.append(f"reinforcement '{name}': neither end lies on the ground surface")
            continue
        dx, dy = tip[0] - head[0], tip[1] - head[1]
        L = math.hypot(dx, dy)
        incl = math.degrees(math.atan2(-dy, abs(dx)))
        if not 0.0 <= incl <= 80.0:
            reasons.append(f"reinforcement '{name}': inclination {incl:.1f} deg below the "
                           f"horizontal is not available")
            continue
        rf = _num(r.findtext("ReinforcementForceReductionFactor"), 1.0) or 1.0
        pf = _num(r.findtext("PulloutReductionFactor"), 1.0) or 1.0
        bl = _num(r.findtext("BondLength"))
        bond = _num(r.findtext("PulloutResistance")) * math.pi * _num(r.findtext("BondDiameter")) / pf
        a = {"type": "anchor", "name": name, "head": list(head), "inclination": incl,
             "length": L, "spacing": _num(r.findtext("Spacing"), 1.0) or 1.0,
             "tensile_capacity": _num(r.findtext("TensileCapacity")) / rf,
             "application": "active", "_tip": list(tip)}
        if bond > 0 and bl > 0:
            a.update(bond_strength=bond, bond_length=min(bl, L))
        out.append(a)
    return out


def _closest(p, a, b):
    """Vector from p to the closest point of the segment a-b."""
    ax, ay = a
    dx, dy = b[0] - ax, b[1] - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return ax + t * dx - p[0], ay + t * dy - p[1]


def _tension_crack(tc: ET.Element | None, dps, gw: float, reasons: list[str],
                   has_pore_water: bool = True) -> dict | None:
    """A SLOPE/W tension crack as brink's ``tension_crack`` (None: no crack).

    ``TensionOption`` Line: the crack zone's bottom is the line through the
    data points (as Slide's); without an option there is no crack, even
    where the element keeps a unit weight of water or data points ('Basic
    Probabilistic Stability Analysis' 1 keeps a line 2 m below the crest;
    SLOPE/W's critical mass runs up to the ground through it).
    ``PctFilledWithWater`` is read as the fraction of the crack's depth
    under water (1: full; checked by the factor of safety of 'Tension
    cracks' 4).  ``Angle`` (a crack where a slice base is steeper than the
    angle) is not in brink."""
    if tc is None:
        return None
    opt = (tc.findtext("TensionOption") or "").strip()
    if opt in ("", "None"):
        return None
    if opt != "Line":
        reasons.append(f"tension crack option {opt} (crack where the base is steeper than an "
                       f"angle) is not available")
        return None
    line = sorted((dps[int(i.text) - 1] for i in tc.find("DataPoints")), key=lambda p: p[0])
    if any(b[0] - a[0] <= 1e-9 for a, b in zip(line[:-1], line[1:])):
        reasons.append("a tension crack line that is not single-valued in x is not available")
        return None
    pct = _num(tc.findtext("PctFilledWithWater"))
    gwc = _num(tc.findtext("UnitWaterWeight"), gw)
    water = "dry" if pct <= 0 else ("full" if pct >= 1 else {"fraction": pct})
    out = {"line": [list(p) for p in line], "water": water}
    if pct > 0:
        if has_pore_water and abs(gwc - gw) > 1e-9:
            reasons.append(f"tension crack water unit weight {gwc:g} differs from the "
                           f"analysis' {gw:g}")
        out["unit_weight_water"] = gwc
    return out


def _surcharge_loads(su: ET.Element, dps, ground, reasons: list[str]) -> list[dict]:
    """A SLOPE/W surcharge as distributed loads.  The surcharge is a line
    above the ground and ``Pressure`` a unit weight (kN/m3): the load on a
    slice is the unit weight times the height of the line above the ground,
    per horizontal metre (checked on GeoStudio's slice tables: 'Surcharge
    Loads' 2, slice 20.95-22.00 m: 20 x 4.5625 m x 1.050 m = 95.81 kN/m; a
    line 0.1 m above the ground in 'Footing bearing capacity': 302 and 552 kPa
    for 3020 and 5520).  By default it acts vertically; with ``Direction``
    Normal it acts normal to the ground with the same vertical part (the
    slice tables give SurchargeForceX = SurchargeForceY tan(alpha),
    'Material Model Mohr Coulomb' 2), i.e. a pressure of gamma h / cos(alpha)
    per horizontal metre in brink's convention.  One load per straight piece
    of ground and of the surcharge line."""
    import numpy as np
    gam = _num(su.findtext("Pressure"))
    how = (su.findtext("Direction") or "Vertical").strip()
    if how not in ("Vertical", "Normal"):
        reasons.append(f"surcharge direction {how} is not available")
        return []
    P = sorted((dps[int(i.text) - 1] for i in su.find("DataPoints")), key=lambda p: p[0])
    if any(b[0] - a[0] <= 1e-9 for a, b in zip(P[:-1], P[1:])):
        reasons.append("a surcharge line that is not single-valued in x is not available")
        return []
    G = np.asarray(ground, float)
    sx, sy = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    xs = sorted({*sx.tolist(), *[x for x in G[:, 0] if sx[0] < x < sx[-1]]})
    h = lambda x: float(np.interp(x, sx, sy) - np.interp(x, G[:, 0], G[:, 1]))   # noqa: E731
    pts = []
    for a, b in zip(xs[:-1], xs[1:]):
        ha, hb = h(a), h(b)
        pts.append(a)
        if ha * hb < 0:                              # the line crosses the ground
            pts.append(a + (b - a) * ha / (ha - hb))
    pts.append(xs[-1])
    out = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a < 1e-5:                             # a vertical step of the ground
            continue
        ha, hb = max(h(a), 0.0), max(h(b), 0.0)
        if ha <= 1e-12 and hb <= 1e-12:
            continue
        ga, gb = (float(np.interp(x, G[:, 0], G[:, 1])) for x in (a, b))
        q, direction = [gam * ha, gam * hb], 270.0
        if how == "Normal":
            al = math.atan2(gb - ga, b - a)
            q = [v / math.cos(al) for v in q]
            # inward normal of the ground (the soil lies below it)
            direction = math.degrees(math.atan2(-math.cos(al), math.sin(al))) % 360.0
        out.append({"type": "distributed", "points": [[a, ga], [b, gb]],
                    "intensity": q, "direction": direction})
    return out


def to_model(an: GszAnalysis, surface: str = "critical") -> dict:
    """brink model (format 0.6) of a SLOPE/W analysis, analysed on
    GeoStudio's critical slip surface.  Raises :class:`UnsupportedGsz` with
    every reason the analysis cannot be expressed."""
    reasons: list[str] = []
    if an.kind != "SLOPE/W":
        raise UnsupportedGsz([f"not a SLOPE/W analysis ({an.kind})"])
    method = METHODS.get(an.method)
    if method is None:
        reasons.append(f"method {an.method} is not available")
    e = an.stability
    if e is None:
        raise UnsupportedGsz(["no stability settings"])
    if an.critical is None:
        reasons.append("no solved critical slip surface stored in the file")

    # --- geometry and materials ------------------------------------------
    pts, regions = _geometry(an)
    rm = _region_materials(an)
    mats = {int(m.findtext("ID")): m for m in an.xml.find("Materials")}
    materials, used, polys, out_regions = {}, {}, [], []
    for rid, ids in regions.items():
        mid = rm.get(rid)
        if mid is None:
            continue                     # a region without material (excavated)
        m = mats[mid]
        name = m.findtext("Name")
        if name not in materials:
            mm = _material(m, reasons)
            if mm is not None:
                materials[name] = mm
        used[mid] = name
        poly = [pts[i] for i in ids]
        polys.append(poly)
        out_regions.append({"material": name, "polygon": [list(p) for p in poly]})
    if not out_regions:
        raise UnsupportedGsz(reasons + ["no region has a material"])

    # --- pore water --------------------------------------------------------
    # 'Parent' takes the pore pressures of the parent analysis: followed while
    # the parent is a SLOPE/W analysis (its piezometric line or r_u); a
    # SEEP/W or SIGMA/W parent (finite-element pore pressures) is not
    # available.  'Parent' without a parent analysis has nothing to take and
    # is ignored.
    water = None
    src, wat = an, an.water
    byid = {a_.id: a_ for a_ in an.siblings}
    for _ in range(20):
        opt = wat.findtext("ResultInputInfo/Option") if wat is not None else None
        if opt != "Parent" or src.parent_id is None:
            break
        par = byid.get(src.parent_id)
        if par is None or par.kind != "SLOPE/W":
            reasons.append(f"pore pressures from the parent analysis "
                           f"({par.kind if par else 'missing'}) are not available")
            break
        src, wat = par, par.water
    se = src.stability if src.stability is not None else e
    ii = e.findtext("InitialInputInfo/Option")
    if ii is not None and not (ii == "Parent" and an.parent_id is None):
        par = byid.get(an.parent_id)
        reasons.append(f"initial stresses or pore pressures from the parent analysis "
                       f"({par.kind if par else ii}) are not available")
    gw = _num(wat.findtext("UnitWaterWeight"), 9.807) if wat is not None else 9.807
    dps = _datapoints(se)
    piez = se.find("PiezometricSurfaces")
    ru = se.find("MaterialUsesRuParams")
    bb = se.find("MaterialUsesBBarParams")
    if bb is not None:
        # excess pore pressure: the weight of the materials marked IsIncluded
        # times B-bar of the material below
        incl = any(p.find("Entry") is not None and p.find("Entry").get("IsIncluded") == "true"
                   for p in bb)
        bbar = any(_num(p.find("Entry").get("Function")) for p in bb if p.find("Entry") is not None)
        if incl and bbar:
            reasons.append("excess pore pressure from B-bar is not available")
    if opt == "PiezoSurface" and piez is not None and len(piez):
        if len(piez) > 1:
            reasons.append("more than one piezometric line is not available")
        p = piez[0]
        pid = p.findtext("ID")
        line = [dps[int(i.text) - 1] for i in p.find("DataPoints")]
        mup = se.find("MaterialUsesPiezs")
        uses = {int(u.get("ID")): u.get("UsesID") for u in (mup if mup is not None else [])}
        for mid, name in used.items():
            if uses.get(mid) != pid:
                reasons.append(f"material '{name}' does not use the piezometric line; brink "
                               f"applies one water table to every material")
        for mid, name in used.items():
            s = mats[mid].find("StressStrain")
            if _num(s.findtext("UnsatPhiB")) > 0:
                reasons.append(f"material '{name}': suction strength (phi_b "
                               f"{_num(s.findtext('UnsatPhiB')):g} deg) is not available")
            elif (s.findtext("SlopeSuctionModel") == "Function"
                  and mats[mid].find("Hydraulic") is not None
                  and mats[mid].find("Hydraulic").get("VolWCFnNum")):
                # suction strength from the water-content function (the
                # model is set on every material; it acts only on a material
                # with a water-content function)
                reasons.append(f"material '{name}': suction strength from the water-content "
                               f"function is not available")
        if any(x2 <= x1 for (x1, _), (x2, _) in zip(line[:-1], line[1:])):
            reasons.append("the piezometric line is not single-valued in x")
        water = {"water_table": [list(q) for q in line], "unit_weight_water": gw}
    elif opt == "Ru" and ru is not None:
        vals = {}
        for r in ru:
            mid = int(r.findtext("ID"))
            if mid in used:
                vals[used[mid]] = _num(r.find("Entry").get("Function"))
        missing = [n for n in used.values() if n not in vals]
        if missing or len(set(vals.values())) != 1:
            reasons.append(f"r_u differs between materials ({vals}; none: {missing}); "
                           f"brink applies one r_u to every material")
        else:
            water = {"ru": next(iter(vals.values()))}
    elif opt not in (None, "None", "PiezoSurface", "Ru"):
        reasons.append(f"pore-water pressure option {opt} is not available")

    # --- loads and other features --------------------------------------------
    seis = e.find("Seismic")
    kh = _num(seis.get("Horizontal")) if seis is not None else 0.0
    kv = _num(seis.get("Vertical")) if seis is not None else 0.0
    supports = _reinforcement(an, e, _datapoints(e), _upper_envelope(polys), reasons)
    crack = _tension_crack(e.find("TensionCrack"), _datapoints(e), gw, reasons,
                           has_pore_water=water is not None)
    if (e.findtext("Control/DesignFactorID") or "").strip():
        # partial factors (e.g. Eurocode 7): SLOPE/W factors the soil weight
        # and loads slice by slice as favourable or unfavourable and divides
        # the strengths; brink has no partial factors
        reasons.append("partial (design) factors are not available")
    ground = _upper_envelope(polys)
    own = _datapoints(e)                 # the loads' points are this analysis' own
    loads = []
    for su in (e.find("Surcharges") if e.find("Surcharges") is not None else []):
        loads += _surcharge_loads(su, own, ground, reasons)
    for lp in (e.find("LineLoadPoints") if e.find("LineLoadPoints") is not None else []):
        loads.append(_point_load(lp, own))
    ctl = e.find("Control")
    if ctl is not None:
        if (ctl.findtext("IsRapidDrawdown") or "").strip() == "true":
            reasons.append("rapid drawdown is not available")
        if (ctl.findtext("StagedPseudoStaticAnalysis") or "").strip() == "true":
            reasons.append("staged pseudo-static analysis is not available")
    if reasons:
        # one reason per kind (a reinforcement of 39 layers gave 39 copies)
        raise UnsupportedGsz(list(dict.fromkeys(reasons)))

    # --- surface ----------------------------------------------------------
    c = an.critical
    if c.circular:
        surf = {"type": "circle", "center": list(c.center), "radius": c.radius}
    else:
        surf = {"type": "polyline", "points": [list(p) for p in c.base]}
    n_sl = e.findtext("SlipSurface/NumberOfSlicesPerSlip")
    model = {
        "brink": "0.4",
        "title": an.name,
        "units": "SI",
        "geometry": {"ground_surface": ground,
                     "base_y": min(y for P in polys for _, y in P)},
        "materials": materials,
        "regions": out_regions,
        "analysis": {"methods": [method],
                     "slices": int(n_sl) if n_sl else DEFAULT_SLICES,
                     "surface": surf},
    }
    if water:
        model["water"] = water
    if loads:
        model["loads"] = loads
    # the failure direction: SLOPE/W's DirectionOfSlip if given, else from
    # its slice table (listed from right to left when the mass moves toward
    # -x); stated explicitly so that brink does not guess it from the ground
    cols = c.columns
    moves_left = len(cols) > 1 and cols[0]["XLeft"] > cols[-1]["XLeft"]
    stated = (e.findtext("SlipSurface/DirectionOfSlip") or "").strip()
    if stated in ("LeftToRight", "RightToLeft") and (stated == "RightToLeft") != moves_left:
        raise UnsupportedGsz([f"DirectionOfSlip {stated} contradicts the order of the slice table"])
    model["brink"] = "0.6"
    model["analysis"]["failure_direction"] = "right_to_left" if moves_left else "left_to_right"
    if kh or kv:
        # SLOPE/W's Vertical acts downward when positive: its slice tables
        # give SeismicForceY = +Vertical x ColumnWeight, in the sense of the
        # weight ('Maccaferri 37 m High MSE Wall' 3-6), as brink's kv
        model["seismic"] = {"kh": kh}
        if kv:
            model["seismic"]["kv"] = kv
    if supports:
        # brink points an anchor into the slope, against the failure
        # direction (model.build_supports); SLOPE/W's own tip must be there
        sgn = 1.0 if model["analysis"]["failure_direction"] == "left_to_right" else -1.0
        for s in supports:
            tip = s.pop("_tip")
            a_ = math.radians(s["inclination"])
            tx = s["head"][0] - sgn * s["length"] * math.cos(a_)
            ty = s["head"][1] - s["length"] * math.sin(a_)
            if math.hypot(tx - tip[0], ty - tip[1]) > 1e-6 * max(1.0, s["length"]):
                raise UnsupportedGsz([f"reinforcement '{s['name']}' points out of the slope "
                                      f"(against the failure direction)"])
        model["supports"] = supports
    if crack:
        model["tension_crack"] = crack
    if c.circular:
        # SLOPE/W ends the sliding mass at the exit point it was given even
        # where the circle runs on below the ground and comes up again
        # further on ('Tension cracks', analysis 1: the circle passes
        # through the toe point at x = 30.5 m, runs up to 0.6 m below the
        # toe ground and comes up at x = 38.9 m; SLOPE/W's mass ends at
        # 30.5).  brink analyses the whole circle, so the comparison then
        # takes SLOPE/W's slice bases as a polyline, with the circle's
        # centre as the moment axis.  A circle ended by the tension crack
        # stays a circle when brink ends it at the same point.
        from .geometry import Circle
        from .lem import surface_ground_interval, truncate_at_crack
        from .model import load
        g_ = load(model).ground
        circ = Circle(*c.center, c.radius)
        iv = surface_ground_interval(g_, circ)
        if iv is not None:
            iv, _ = truncate_at_crack(g_, circ, iv)
        x0, x1 = c.base[0][0], c.base[-1][0]
        if iv is None or abs(iv[0] - x0) > 1e-6 or abs(iv[1] - x1) > 1e-6:
            c.truncated = True
            model["analysis"]["surface"] = {"type": "polyline", "points": [list(p) for p in c.base]}
            if method in ("bishop", "ordinary"):
                model["analysis"]["axis"] = list(c.center)
    ax = e.find("SlipSurface/Axis")
    if not c.circular and method in ("bishop", "ordinary"):
        if ax is None:
            raise UnsupportedGsz(["non-circular Bishop/Ordinary without a moment axis"])
        model["analysis"]["axis"] = list(dps[int(ax.get("ID")) - 1])
    return model


def interslice_function_check(c: CriticalSlip) -> dict | None:
    """The interslice function GeoStudio used, from its stored interslice
    forces: f = X / (lambda E) at each interior slice boundary, and its
    largest difference from 1 (Spencer) and from the half-sine
    sin(pi (x - x_left) / (x_right - x_left)) (brink's 'gle').  None when not
    available."""
    if not c.lam:
        return None
    xs = [p[0] for p in c.base]
    x0, x1 = min(xs), max(xs)
    f, dev_c, dev_s = [], 0.0, 0.0
    for r in c.interslice:
        E, X, x = (r.get("IntercolumnNormalForce"), r.get("IntercolumnVerticalShearForce"),
                   r.get("XZCoord"))
        if E and X is not None and x is not None and abs(E) > 1e-9:
            v = X / (c.lam * E)
            f.append(v)
            dev_c = max(dev_c, abs(v - 1.0))
            dev_s = max(dev_s, abs(v - math.sin(math.pi * (x - x0) / (x1 - x0))))
    if not f:
        return None
    return {"min": min(f), "max": max(f), "max_diff_constant": dev_c,
            "max_diff_half_sine": dev_s}
