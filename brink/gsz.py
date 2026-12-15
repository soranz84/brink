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
    return {"max_suction_strength_kpa": float(suc),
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


def to_model(an: GszAnalysis, surface: str = "critical") -> dict:
    """brink model (format 0.4) of a SLOPE/W analysis, analysed on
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
    if kv:
        reasons.append(f"vertical seismic coefficient {kv:g} is not available")
    for tag, what in (("Surcharges", "surcharge loads"), ("TensionCrack", "tension crack"),
                      ("ReinforcementLines", "reinforcement"), ("LineLoadPoints", "point loads")):
        el = e.find(tag)
        if el is not None and (len(el) or el.attrib):
            reasons.append(f"{what}: not yet converted")
    ctl = e.find("Control")
    if ctl is not None:
        if (ctl.findtext("IsRapidDrawdown") or "").strip() == "true":
            reasons.append("rapid drawdown is not available")
        if (ctl.findtext("StagedPseudoStaticAnalysis") or "").strip() == "true":
            reasons.append("staged pseudo-static analysis is not available")
    if reasons:
        raise UnsupportedGsz(reasons)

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
        "geometry": {"ground_surface": _upper_envelope(polys),
                     "base_y": min(y for P in polys for _, y in P)},
        "materials": materials,
        "regions": out_regions,
        "analysis": {"methods": [method],
                     "slices": int(n_sl) if n_sl else DEFAULT_SLICES,
                     "surface": surf},
    }
    if water:
        model["water"] = water
    if kh:
        model["seismic"] = {"kh": kh}
    if c.circular:
        # SLOPE/W ends the sliding mass at the exit point it was given even
        # where the circle runs on below the ground and comes up again
        # further on ('Tension cracks', analysis 1: the circle passes
        # through the toe point at x = 30.5 m, runs up to 0.6 m below the
        # toe ground and comes up at x = 38.9 m; SLOPE/W's mass ends at
        # 30.5).  brink analyses the whole circle, so the comparison then
        # takes SLOPE/W's slice bases as a polyline, with the circle's
        # centre as the moment axis.
        from .geometry import Circle
        from .lem import surface_ground_interval
        from .model import load
        iv = surface_ground_interval(load(model).ground, Circle(*c.center, c.radius))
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
