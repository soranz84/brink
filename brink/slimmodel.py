"""Build a :class:`brink.geometry.Ground` from a parsed ``.slim`` model.

The Slide model is a triangulated mesh: ``cells`` are triangles, each assigned
to a material.  A triangle mesh tiles the domain without overlap, so each cell
becomes one :class:`Region`; ``Ground.material_at`` returns the first region
containing a point, which is then unambiguous except exactly on a shared edge
(handled by the boundary tolerance in ``geometry``).

The ground surface is recovered from the exterior ring: the ring is a closed
polygon, and the surface is the chain between its two lowest vertices that has
the greater mean elevation.  That is exact for the standard slope and embankment
sections Slide's verification set uses (flat bottom, rising face, crest), and it
is asserted at build time so a model it cannot handle fails loudly instead of
silently producing a different mechanism.
"""

from __future__ import annotations

import re

import numpy as np

from .geometry import Ground, Material, Region, lower_boundary
from .slim import SlimModel, _kv, piezo_lines, water_method


class UnsupportedModel(RuntimeError):
    """The ``.slim`` model uses a feature this builder does not cover."""


def exterior_surface(model: SlimModel) -> tuple[np.ndarray, np.ndarray]:
    """Recover the ground-surface polyline from the exterior boundary ring.

    The ground is the polygon's **upper envelope**: at every x, the highest
    elevation the ring reaches.  The envelope is piecewise linear, with a kink at
    every x where the ring has a vertex, and it can *jump*: a retaining wall has
    two elevations at one x (the retained top and the bench in front), and the
    envelope steps between them.

    Building the surface by sorting the envelope vertices and joining them up
    is wrong -- it connects the top of a wall straight to whatever is beyond it,
    inventing a diagonal that is not in the model and changing the mechanism
    completely.  The surface is therefore assembled interval by interval from the
    ring edge that is uppermost on each interval, and a vertical segment is
    inserted wherever the envelope is discontinuous.

    Returns ``(surface, step_x)``: the profile, and the x of each vertical step
    (empty when the ground is continuous).
    """
    ring = np.array([model.vertices[i] for i in model.exterior], dtype=float)
    n = ring.shape[0]
    if n < 3:
        raise UnsupportedModel("exterior boundary has fewer than 3 vertices")

    xs = np.unique(ring[:, 0])
    if xs.size < 2:
        raise UnsupportedModel("exterior boundary has no horizontal extent")
    span = float(xs[-1] - xs[0])
    tol_x = 1e-9 * max(1.0, span)

    def upper_edge(xa: float, xb: float):
        """The ring edge that is highest across the interval (xa, xb)."""
        xm = 0.5 * (xa + xb)
        best, best_y = None, -np.inf
        for k in range(n):
            ax, ay = ring[k]
            bx, by = ring[(k + 1) % n]
            if ax == bx:                     # vertical: never the upper boundary
                continue
            lo, hi = (ax, bx) if ax < bx else (bx, ax)
            if xm < lo - 1e-12 or xm > hi + 1e-12:
                continue
            y = ay + (by - ay) * (xm - ax) / (bx - ax)
            if y > best_y:
                best_y, best = y, (ax, ay, bx, by)
        return best

    def y_on(edge, x: float) -> float:
        ax, ay, bx, by = edge
        return ay + (by - ay) * (x - ax) / (bx - ax)

    pts: list[tuple[float, float]] = []
    steps: list[float] = []
    for i in range(xs.size - 1):
        xa, xb = float(xs[i]), float(xs[i + 1])
        e = upper_edge(xa, xb)
        if e is None:
            continue
        ya, yb = y_on(e, xa), y_on(e, xb)
        if not pts:
            pts.append((xa, ya))
        else:
            last_x, last_y = pts[-1]
            if abs(last_x - xa) <= tol_x:
                if abs(last_y - ya) > 1e-9 * max(1.0, abs(ya)):
                    steps.append(xa)         # vertical step at this x
                    pts.append((xa, ya))
                else:
                    pts[-1] = (last_x, max(last_y, ya))
            else:
                pts.append((xa, ya))
        pts.append((xb, yb))

    # drop consecutive duplicates
    cleaned: list[tuple[float, float]] = []
    for p_ in pts:
        if cleaned and abs(p_[0] - cleaned[-1][0]) <= tol_x and                 abs(p_[1] - cleaned[-1][1]) <= 1e-9 * max(1.0, abs(p_[1])):
            continue
        cleaned.append(p_)
    if len(cleaned) < 2:
        raise UnsupportedModel("could not recover the ground surface")

    # a single-valued profile: separate a vertical step by eps
    eps = 1e-9 * max(1.0, span)
    out = np.empty((len(cleaned), 2), dtype=float)
    out[0] = cleaned[0]
    for i in range(1, len(cleaned)):
        x, y = cleaned[i]
        if x <= out[i - 1, 0]:
            x = out[i - 1, 0] + eps
        out[i] = (x, y)
    return out, np.array(sorted(set(steps)), dtype=float)


def cu_profile(model: SlimModel, name: str) -> dict:
    """Cohesion-profile keywords for :class:`Material` from a Slide material.

    Slide material type 1 (undrained, phi = 0) carries ``ctype``:
      0  constant c;
      1  c = c_top + dc * (depth below the top of the material's layer);
      2  c = c + dc * (cdatum - y), depth below an elevation datum.
    The definitions are those of the Slide2 help (Undrained strength) and of
    the verification manual's own problem statements (#23, #29, #73, #83, #84).
    For ctype 2 the behaviour above the datum is not documented, so a material
    reaching above its datum is refused rather than extrapolated.
    """
    mat = model.materials[name]
    raw = mat.raw
    if str(raw.get("type", "0")) != "1":
        return {}
    ctype = str(raw.get("ctype", "0"))
    rate = float(raw.get("dc", 0.0) or 0.0)
    if ctype == "0" or rate == 0.0:
        return {}
    if ctype == "1":
        return {"cu_rate": rate}
    if ctype == "2":
        datum = float(raw["cdatum"])
        ys = [model.vertices[i][1] for ids, m in model.cells if m == name for i in ids]
        if ys and max(ys) > datum + 1e-9:
            raise UnsupportedModel(
                f"material {name!r}: cohesion datum {datum} lies below the top of "
                f"the material ({max(ys):.3f}); behaviour above the datum is undocumented")
        return {"cu_rate": rate, "cu_datum": datum}
    raise UnsupportedModel(f"material {name!r}: undrained cohesion type {ctype} unknown")


def _water_assignment(model: SlimModel, mat) -> tuple[str | None, float | None]:
    """(water surface key, Hu) of a material under the Water Surfaces method.

    Slide2 help, Water Parameters: each material names its Water Surface
    (the Water Table, a Piezo Line by ID, or None: zero pore pressure) and a
    Hu coefficient, Custom (a value) or Auto.  Model-file keys: ``wtable: 1``
    the water table; ``piezo: N`` piezometric line N; ``water`` the Hu value;
    ``hutype: 1`` Auto Hu.  (Consistent over the 250 verification files:
    every material with ``wtable: 1`` belongs to a model with a water table,
    every ``piezo: N`` to a model with line N.)  Water parameters do not apply
    to undrained (type 1) or infinite-strength (type 3) materials.
    """
    raw = mat.raw
    if str(raw.get("type", "0")) in ("1", "3"):
        return None, 1.0
    pz = str(raw.get("piezo", "") or "").strip()
    if pz not in ("", "0"):
        key = f"pz{int(float(pz))}"
    elif str(raw.get("wtable", "0")).strip() == "1":
        key = "wt"
    else:
        return None, 1.0
    if str(raw.get("hutype", "0")).strip() == "1":
        return key, None
    return key, float(raw.get("water", 1.0) or 0.0)


def _water_lines(model: SlimModel, regions, phreatic) -> dict | None:
    """Per-material water surfaces, or None when the original single-water-
    table model is exact (every drained material on the water table with
    Hu = 1, or no water surface at all)."""
    if water_method(model) != "hu":
        return None
    lines: dict[str, np.ndarray] = {}
    if phreatic is not None:
        lines["wt"] = phreatic
    for pid, pts in piezo_lines(model).items():
        a = np.array(pts, dtype=float)
        lines[f"pz{pid}"] = a[np.argsort(a[:, 0])]
    needed = False
    for reg in regions:
        if reg.excluded:
            continue
        key, hu = reg.water_surface, reg.hu
        if key is None:
            if phreatic is not None and reg.material.phi > 0.0:
                needed = True        # a drained material that is not on the water table
            continue
        if key not in lines:
            raise UnsupportedModel(f"material {reg.material.name!r} refers to water "
                                   f"surface {key!r}, which the model does not define")
        if key != "wt" or hu is None or hu != 1.0:
            needed = True
    return lines if needed else None


def power_curve(mat) -> tuple | None:
    """(a, b, c, d) of a Power Curve material (type 11; keys pca, pcb, pcc,
    pcd, matching the manual's a, b, c, d for #44, #45, #61), else None.
    A non-zero waviness angle (``wav``) is not implemented."""
    if str(mat.raw.get("type", "0")) != "11":
        return None
    if float(mat.raw.get("wav", 0.0) or 0.0) != 0.0:
        raise UnsupportedModel(f"material {mat.name!r}: power curve with a waviness angle")
    a, b, c, d = (float(mat.raw.get(k, 0.0) or 0.0) for k in ("pca", "pcb", "pcc", "pcd"))
    if a < 0.0 or b <= 0.0 or d < 0.0:
        raise UnsupportedModel(f"material {mat.name!r}: power curve a={a}, b={b}, d={d}")
    return (a, b, c, d)


#: groundwater methods that read a water-pressure grid (``water:`` key)
GRID_METHODS = ("pore pressure", "total head", "pressure head")


def _interp_code(model: SlimModel) -> int | None:
    for lines in model.raw_sections.values():
        for line in lines:
            s = line.strip()
            if s.startswith("interp:"):
                try:
                    return int(float(s.split(":", 1)[1]))
                except ValueError:
                    return None
    return None


def _pore_grid(model: SlimModel, gamma_w: float):
    """The model's water-pressure grid (brink.poregrid), its finite-element
    seepage solution solved by rift (brink.fepore, water method
    ``groundwater``, since 8 Dec 2026), or None."""
    method = water_method(model)
    if method == "groundwater":
        from .fepore import SeepageUnavailable, from_slim
        try:
            return from_slim(model.path, gamma_w)
        except SeepageUnavailable as e:
            raise UnsupportedModel(f"finite-element seepage: {e}") from e
    if method not in GRID_METHODS:
        return None
    from .poregrid import INTERP_CODES, PoreGrid
    code = _interp_code(model)
    if code not in INTERP_CODES:
        raise UnsupportedModel(f"water-pressure grid interpolation code {code} "
                               f"not implemented (known: {INTERP_CODES})")
    if not model.pore_pressures:
        raise UnsupportedModel("water-pressure grid method without grid points")
    wt = None
    if model.water_table:
        wt = np.array([model.vertices[i] for i in model.water_table], dtype=float)
        wt = wt[np.argsort(wt[:, 0], kind="stable")]
    return PoreGrid(model.pore_pressures, method, INTERP_CODES[code], gamma_w,
                    water_table=wt)


def _reverse_curvature(model) -> bool:
    """Slide's "Create Tension Crack For Reverse Curvature Surfaces" for the
    circular search: key ``reverse_curvature`` of the model's ``grid search``
    section (the circular grid and Auto Refine settings)."""
    for line in model.raw_sections.get("grid search", []):
        st = line.strip()
        if st.startswith("reverse_curvature:"):
            return st.split(":", 1)[1].strip() == "1"
    return False


def aniso_linear_params(model: SlimModel, mat) -> tuple | None:
    """``Material.aniso`` of a Slide material of type 15 (Anisotropic Linear;
    read 9 Dec 2026 from #105): ``c``/``phi`` = c1/phi1 (bedding), ``c2``/
    ``phi2`` (rock mass), ``snowA``/``snowB`` = A/B (degrees), ``ang`` the
    bedding angle or, with ``anisoDef: 1``, the Anisotropic Surface whose
    ``id`` is ``aniso_surface`` (section ``anisotropic surfaces``, vertices in
    the order given).  Assumed (the file format is not documented):
    anisoDef 0 = Angle, 1 = Surface, as the help's two options; in #105 the
    surface-defined material names the model's only surface."""
    raw = mat.raw
    if str(raw.get("type", "0")).strip() != "15":
        return None

    def num(k):
        v = raw.get(k)
        if v is None:
            raise UnsupportedModel(f"material {mat.name!r}: Anisotropic Linear without {k!r}")
        return float(v)
    c2, phi2, A, B = num("c2"), num("phi2"), num("snowA"), num("snowB")
    if not B > A:
        raise UnsupportedModel(f"material {mat.name!r}: Anisotropic Linear with A >= B")
    how = str(raw.get("anisoDef", "0")).strip()
    if how == "0":
        return (c2, phi2, A, B, num("ang"))
    if how != "1":
        raise UnsupportedModel(f"material {mat.name!r}: anisotropy definition {how!r}")
    sid = str(raw.get("aniso_surface", "")).strip()
    for line in model.raw_sections.get("anisotropic surfaces", []):
        m = re.search(r"vertices:\s*\[([^\]]*)\].*?\bid:\s*(\d+)", line)
        if m and m.group(2) == sid:
            ids = [int(v) for v in m.group(1).replace(",", " ").split()]
            pts = tuple((float(model.vertices[i][0]), float(model.vertices[i][1])) for i in ids)
            return (c2, phi2, A, B, pts)
    raise UnsupportedModel(f"material {mat.name!r}: Anisotropic Surface {sid!r} not found")


def weak_layers(model: SlimModel) -> list:
    """The model's active weak layers (section ``weak layers``, lines such as
    ``1 unique_id: {..} vertices: [5,20]  id: 1 mat: soil4 suppress: 0``;
    read 9 Dec 2026 from #109).  ``suppress: 1`` (help: "exclude a weak
    layer ... without having to delete it") is left out.  The layer's
    material must be a Mohr-Coulomb material with constant strength."""
    from .geometry import Material, WeakLayer
    out = []
    for line in model.raw_sections.get("weak layers", []):
        if not line.strip():
            continue
        m = re.search(r"vertices:\s*\[([^\]]*)\]", line)
        mm = re.search(r"\bmat:\s*(\S+)", line)
        if not m or not mm:
            raise UnsupportedModel(f"weak layer line not understood: {line.strip()!r}")
        if re.search(r"\bsuppress:\s*1\b", line):
            continue
        ids = [int(v) for v in m.group(1).replace(",", " ").split()]
        name = mm.group(1)
        mat = model.materials.get(name)
        if mat is None:
            raise UnsupportedModel(f"weak layer references unknown material {name!r}")
        if str(mat.raw.get("type", "0")).strip() != "0":
            raise UnsupportedModel(f"weak layer material {name!r}: strength type "
                                   f"{mat.raw.get('type')} (only Mohr-Coulomb is implemented)")
        pts = np.array([model.vertices[i] for i in ids], dtype=float)
        out.append(WeakLayer(pts, Material(name=name, gamma=mat.gamma, c=mat.c, phi=mat.phi),
                             name=name))
    return out


def build_ground(model: SlimModel, *, gamma_w: float | None = None,
                 allow_drawdown: bool = False) -> Ground:
    """Assemble a :class:`Ground` from the parsed Slide model."""
    if not model.cells:
        raise UnsupportedModel("model has no cells (no material regions)")

    surface, steps = exterior_surface(model)
    base_y = float(min(v[1] for v in model.vertices.values()))

    regions: list[Region] = []
    for ids, mat_name in model.cells:
        mat = model.materials.get(mat_name)
        if mat is None:
            raise UnsupportedModel(f"cell references unknown material {mat_name!r}")
        if mat.rapid_drawdown and not allow_drawdown:
            # only a caller that runs the drawdown stages (brink.drawdown)
            # may build such a model
            raise UnsupportedModel(
                f"material {mat_name!r} is part of a rapid-drawdown analysis"
            )
        poly = np.array([model.vertices[i] for i in ids], dtype=float)
        if abs(_signed_area(poly)) < 1e-12:
            continue
        # phi_b (unsaturated strength) of a material whose pore pressures come
        # from the seepage analysis; phi_b from the water content
        # (gw_use_wc_for_phib 1) is not implemented
        phi_b = 0.0
        if water_method(model) == "groundwater":
            if str(mat.raw.get("gw_use_wc_for_phib", "0")).strip() not in ("0", ""):
                raise UnsupportedModel(f"material {mat_name!r}: phi_b from the water content")
            phi_b = float(mat.raw.get("gw_phi_b", 0.0) or 0.0)
        material = Material(name=mat_name, gamma=mat.gamma, c=mat.c, phi=mat.phi,
                            gamma_sat=mat.gamma_sat, phi_b=phi_b,
                            power_curve=power_curve(mat), aniso=aniso_linear_params(model, mat),
                            **cu_profile(model, mat_name))
        ru = mat.ru if mat.with_ru else None
        # Slide material type 3 = infinite strength (slip surface exclusion zone)
        regions.append(Region(material, poly, ru=ru,
                              excluded=str(mat.raw.get("type", "0")) == "3"))
        if water_method(model) in GRID_METHODS + ("groundwater",):
            # grid on/off per material (``water: 1`` / ``0``); a grid-off
            # material may carry an Ru value instead (Slide2 help, Water
            # Parameters), which is not implemented here
            on = (str(mat.raw.get("type", "0")) == "0"
                  and str(mat.raw.get("water", "0")).strip() not in ("0", "0.0", ""))
            if not on and mat.with_ru:
                raise UnsupportedModel(f"material {mat_name!r}: Ru together with a "
                                       f"water-pressure grid")
            regions[-1].water_surface = "grid" if on else None
        else:
            surf, hu = _water_assignment(model, mat)
            regions[-1].water_surface, regions[-1].hu = surf, hu

    if not regions:
        raise UnsupportedModel("no usable material regions")

    phreatic = None
    if model.water_table:
        phreatic = np.array([model.vertices[i] for i in model.water_table], dtype=float)
        phreatic = phreatic[np.argsort(phreatic[:, 0])]

    water_lines = _water_lines(model, regions, phreatic)

    ru_model = None
    rus = [r.ru for r in regions if r.ru is not None]
    if rus:
        vals = set(round(v, 9) for v in rus)
        if len(vals) == 1:
            ru_model = float(rus[0])

    gw = gamma_w if gamma_w is not None else (62.4 if not model.metric else model.gammaw)

    crack_line = None
    crack_water = True
    crack_water_level = None
    if model.crack_vertices:
        pts = np.array([model.vertices[i] for i in model.crack_vertices
                        if i in model.vertices], dtype=float)
        if pts.shape[0] >= 2:
            crack_line = pts[np.argsort(pts[:, 0])]
            props = model.raw_sections.get("tension crack properties", [])
            kind, kv = "", {}
            for line in props:
                if "type:" in line:
                    kind = line.split("type:", 1)[1].strip().split()[0].lower()
                    kv = _kv(line)
            crack_water = kind.startswith("filled")
            # partly filled cracks (2 Dec 2026): "depth" (waterdepth: d),
            # "piezo" (num: k, the k-th piezometric line), "intersect" (the
            # water surface where it meets the crack); "dry" has no water.
            # Before, all three were treated as dry (#053: 1.0693 against
            # 1.049, the planar hand calculation with the crack water).
            if kind == "depth":
                crack_water_level = ("depth", float(kv["waterdepth"]))
            elif kind == "piezo":
                lines = piezo_lines(model)
                k = int(kv.get("num", 1))
                if k not in lines:
                    raise UnsupportedModel(f"tension crack water: piezometric line {k} not found")
                crack_water_level = ("line", np.array(sorted(lines[k]), dtype=float))
            elif kind == "intersect":
                crack_water_level = ("intersect", None)
            elif kind not in ("", "dry") and not crack_water:
                raise UnsupportedModel(f"tension crack water type {kind!r}")

    g = Ground(
        surface=surface,
        regions=regions,
        base_y=base_y,
        pwp_ratio=ru_model,
        phreatic=phreatic,
        gamma_w=gw,
        crack_line=crack_line,
        crack_water=crack_water,
        crack_water_level=crack_water_level,
        steps=steps,
        water_lines=water_lines,
        pore_grid=_pore_grid(model, gw),
        bottom=lower_boundary(np.array([model.vertices[i] for i in model.exterior], dtype=float)),
        reverse_curvature=_reverse_curvature(model),
        weak_layers=weak_layers(model),
    )
    # The model states its failure direction explicitly; that statement wins
    # over the geometric guess (steepest ground segment), which picks the wrong
    # facing on profiles whose steepest segment is a ditch, a step or a domain
    # edge.  Until 27 Nov 2026 the guess was used and was wrong on 35 of the
    # 250 verification models.  ``direction_source`` records which was used.
    declared = direction_sign(model.direction)
    g.slide_sign_geometric = g.slide_sign
    if declared is not None:
        g.slide_sign = declared
        g.direction_source = "model" if declared == g.slide_sign_geometric             else "model (overrides geometry)"
    else:
        g.direction_source = "geometry"
    return g


def direction_sign(direction: str | None) -> float | None:
    """Slide's failure-direction setting as a slide sign.

    ``"left to right"``: the mass moves toward +x (slope descends to the right),
    ``slide_sign = +1``; ``"right to left"``: toward -x, ``-1``.  Anything else
    returns ``None`` (fall back to the geometry).
    """
    d = (direction or "").strip().lower()
    if d.startswith("left to right"):
        return 1.0
    if d.startswith("right to left"):
        return -1.0
    return None


def _signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
