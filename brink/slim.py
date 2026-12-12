"""Reader for Rocscience Slide2 model files (``.slim``).

A ``.slim`` file is a ZIP archive holding one ``.sli`` entry, which is a plain
text model description: a sequence of ``key: value`` lines organised into
sections (``material types:``, ``vertices:``, ``cells:``, ``water table:`` ...).

This module extracts the numerical model -- vertices, material assignment,
ground profile, water table, pore pressures, tension crack, reinforcement,
search grid and analysis settings -- so an independent code can be driven from
exactly the same inputs as Slide instead of from a figure.

Provenance and licensing
------------------------
The ``.slim`` files are Rocscience's material and are *not* redistributed with
this project.  They are read at run time from a user-supplied directory; only
the derived numerical inputs (coordinates, strengths, unit weights) are used,
and each verification report cites the file it came from.  The parser is a
clean-room implementation from the observed file format.

Coordinates and units are taken as written in the file (metric: m, kN, kPa;
imperial: ft, lb, psf) -- no conversion is applied here.
"""

from __future__ import annotations

import os
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

_SECTION_RE = re.compile(r"^([a-z_0-9 ]+):\s*$")


# ---------------------------------------------------------------------------
# low-level lexing
# ---------------------------------------------------------------------------
#: A scenario of a multi-scenario ``.slmd`` file is addressed by a *virtual*
#: path: the archive's name with ``[<model> - <scenario>]`` inserted before the
#: extension, e.g. ``slope stability #104 [MMO - No Seismic].slmd``.  It is
#: a valid file name (characters Windows forbids are replaced by ``-``), so the
#: batch's per-file results keep working.
_SLMD_VIRTUAL_RE = re.compile(r"^(?P<base>.*) \[(?P<tag>[^\[\]]+)\]\.slmd$", re.I)


def _safe(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "-", s).strip()


def slmd_scenarios(path: str) -> list[tuple[str, str, str]]:
    """``[(model name, scenario name, entry name)]`` of a ``.slmd`` archive.

    The ``.slmd`` format (Slide 9, read 8 Dec 2026 from the verification
    files #103--#109): a ZIP archive with a master list (``.slmm``: groups
    ("models") of scenarios, each naming its ``.slsc`` entry), one ``.slsc``
    per scenario (a complete model description in the ``.sli`` text format)
    and one shared ``.slsp`` (materials, support types, functions).
    """
    with zipfile.ZipFile(path) as z:
        mm = [n for n in z.namelist() if n.lower().endswith(".slmm")]
        if not mm:
            raise ValueError(f"{path}: no .slmm entry in the archive")
        text = z.read(mm[0]).decode("latin-1")
    out, model = [], ""
    for m in re.finditer(r'model_name:\s*"([^"]*)"|sc_name:\s*"([^"]*)"\s+'
                         r'sc_filename:\s*"([^"]*)"', text):
        if m.group(1) is not None:
            model = m.group(1)
        else:
            out.append((model, m.group(2), m.group(3)))
    return out


def scenario_path(path: str, model: str, scenario: str) -> str:
    """The virtual path of one scenario of the ``.slmd`` file ``path``."""
    return f"{path[:-5]} [{_safe(model)} - {_safe(scenario)}].slmd"


def _merge_scenario(scenario: str, shared: str) -> str:
    """One scenario's model text completed with the shared project data.

    A scenario's ``material types`` lines carry only per-scenario settings
    (water, anisotropy); strength and unit weight are in the shared file.
    The two lines of a material are joined, scenario keys last (they win in
    ``_kv``).  Sections present only in the shared file (``anchor types``,
    strength functions ...) are appended.
    """
    def blocks(t):
        out, cur = {}, "__header__"
        order = [cur]
        out[cur] = []
        for line in t.splitlines():
            m = _SECTION_RE.match(line.rstrip())
            if m:
                cur = m.group(1).strip()
                if cur not in out:
                    out[cur] = []
                    order.append(cur)
                continue
            out[cur].append(line.rstrip("\r\n"))
        return out, order

    sc, order = blocks(scenario)
    sp, sp_order = blocks(shared)

    def mats(lines):
        d = {}
        for line in lines:
            if "=" in line:
                name, rest = line.split("=", 1)
                d[name.strip()] = rest.strip()
        return d

    shared_m = mats(sp.get("material types", []))
    merged = []
    for line in sc.get("material types", []):
        if "=" not in line:
            merged.append(line)
            continue
        name, rest = line.split("=", 1)
        name = name.strip()
        # "wtable: 0," -- a stray comma after a value in the scenario lines
        rest = re.sub(r",(\s)", r"\1", rest.strip() + " ")
        merged.append(f"  {name} = {shared_m.get(name, '')} {rest}".rstrip())
    for name, rest in shared_m.items():       # materials not mentioned
        if not any(re.match(rf"\s*{re.escape(name)}\s*=", l) for l in merged):
            merged.append(f"  {name} = {rest}")
    sc["material types"] = merged
    for k in sp_order:
        if k in ("__header__", "shared model description", "material types"):
            continue
        if not [l for l in sc.get(k, []) if l.strip()] and [l for l in sp[k] if l.strip()]:
            if k not in sc:
                order.append(k)
            sc[k] = sp[k]
    lines = []
    for k in order:
        if k != "__header__":
            lines.append(f"{k}:")
        lines.extend(sc[k])
    return "\n".join(lines) + "\n"


def _read_scenario_text(path: str) -> str:
    m = _SLMD_VIRTUAL_RE.match(path)
    real = m.group("base") + ".slmd"
    tag = m.group("tag")
    for model, scen, entry in slmd_scenarios(real):
        if f"{_safe(model)} - {_safe(scen)}" == tag:
            with zipfile.ZipFile(real) as z:
                shared = [n for n in z.namelist() if n.lower().endswith(".slsp")]
                sp = z.read(shared[0]).decode("latin-1") if shared else ""
                return _merge_scenario(z.read(entry).decode("latin-1"), sp)
    raise ValueError(f"{real}: no scenario '{tag}'")


def _read_text(path: str) -> str:
    """Return the ``.sli`` text of a ``.slim`` archive (or of a plain file),
    or the merged text of one scenario of a ``.slmd`` archive."""
    if _SLMD_VIRTUAL_RE.match(path):
        return _read_scenario_text(path)
    if path.lower().endswith(".slmd"):
        names = [scenario_path(path, a, b) for a, b, _ in slmd_scenarios(path)]
        raise ValueError(f"{path} holds several scenarios; read one of: "
                         + "; ".join(os.path.basename(n) for n in names))
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".sli")]
            if not names:
                raise ValueError(f"{path}: no .sli entry in the archive")
            return z.read(names[0]).decode("latin-1")
    with open(path, "r", encoding="latin-1") as fh:
        return fh.read()


def _sections(text: str) -> dict[str, list[str]]:
    """Split the model description into ``{section: [lines]}``.

    A section header is a line that ends with a colon and starts at column 0.
    Everything indented beneath it belongs to that section, up to the next
    header.
    """
    out: dict[str, list[str]] = {}
    current = "__header__"
    out[current] = []
    for line in text.splitlines():
        m = _SECTION_RE.match(line.rstrip())
        if m:
            current = m.group(1).strip()
            out.setdefault(current, [])
            continue
        out[current].append(line.rstrip("\n"))
    return out


def _kv(line: str) -> dict[str, str]:
    """Parse ``a: 1 b: 2 c: 3`` into a dict (values may contain spaces)."""
    # Keys are single tokens (letters, digits, underscore).  Allowing spaces in
    # the key pattern makes "STYPE: General gw_wc: 0.4" split after "STYPE:",
    # silently blanking every multi-word value.
    parts = re.split(r"\s+(?=[a-zA-Z_][a-zA-Z_0-9]*:)", " " + line.strip())
    out = {}
    for p in parts:
        if ":" not in p:
            continue
        k, v = p.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def _f(d: dict, key: str, default: float | None = None) -> float | None:
    v = d.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
@dataclass
class SlimMaterial:
    name: str
    c: float
    phi: float
    gamma: float
    #: ``withru`` > 0 means the material carries a pore-pressure ratio ``ru``
    ru: float = 0.0
    with_ru: bool = False
    #: ``rd_undrained`` flag: the material takes part in a rapid-drawdown
    #: analysis (multi-stage; not implemented).  Until 27 Nov 2026 this was
    #: misread as a depth-dependent undrained strength.
    rapid_drawdown: bool = False
    rd_cr: float = 0.0
    #: ``uwbwt``: unit weight below the water table (saturated), if given
    gamma_sat: float | None = None
    raw: dict = field(default_factory=dict)


@dataclass
class SlimModel:
    path: str
    name: str
    units: str
    gammaw: float
    direction: str
    tolerance: float
    max_iter: int
    vertices: dict[int, tuple[float, float]]
    cells: list[tuple[tuple[int, int, int], str]]
    exterior: list[int]
    materials: dict[str, SlimMaterial]
    slices: int
    #: water table polyline as vertex ids (or explicit points)
    water_table: list[int]
    piezo: list[int]
    crack_vertices: list[int]
    pore_pressures: list[tuple[float, float, float]]
    grids: list[dict]
    rinc: int
    specified_circles: list[tuple[float, float, float]]
    seismic: float
    kh: float
    #: vertical seismic coefficient (``seismicv``); not implemented, the
    #: batch skips a model where it is not 0 (12 Dec 2026)
    kv: float = 0.0
    raw_sections: dict[str, list[str]] = field(default_factory=dict)

    # -- conveniences ----------------------------------------------------
    @property
    def surface(self) -> np.ndarray:
        """Ground surface polyline, left to right, from the exterior boundary.

        The exterior boundary is a closed ring; its top chain is the part above
        every cell.  We take the exterior vertices, drop the ones below the
        lowest ground level, and sort by x.  For the standard right-to-left or
        left-to-right slope sections this yields a single-valued profile.
        """
        pts = [self.vertices[i] for i in self.exterior]
        return np.array(pts, dtype=float)

    @property
    def metric(self) -> bool:
        return self.units.startswith("metric")

    def circular_search(self) -> int | None:
        """Slide's circular search method from the ``circularsearch:`` key:
        0 grid search, 1 slope search, 2 auto refine search (consistent with
        every model checked: all 117 files with 0 carry a grid).  ``None`` if
        the key is absent.  (The neighbouring ``search:`` key is NOT read: its
        values contradict the file names and results, e.g. #020-circular has
        ``search: 1`` with a grid and a circular result matching the manual.)"""
        for lines in self.raw_sections.values():
            for line in lines:
                m = re.match(r"\s*circularsearch:\s*(\d+)", line)
                if m:
                    return int(m.group(1))
        return None

    def search_focus(self) -> list[dict]:
        """Search focus objects of the ``search focus`` section.

        Returns ``[{"type": "point", "points": [(x, y)]}, {"type": "line",
        "tangent": True, "points": [(x1, y1), (x2, y2)]}, ...]``.  Their meaning
        for a circular grid search is stated in the Slide2 verification manual
        (problems #20, #37, #59: "a search focus point at the toe" so that the
        surfaces examined "pass through the toe"); a line with ``tangent: yes``
        makes the circles tangent to that line.  Other object types are
        returned as read, for the caller to reject.
        """
        objs: list[dict] = []
        for line in self.raw_sections.get("search focus", []):
            s = line.strip()
            m = re.match(r"^type:\s*(\S+)(.*)$", s)
            if m:
                rest = m.group(2)
                objs.append({"type": m.group(1).lower(),
                             "tangent": bool(re.search(r"tangent:\s*yes", rest)),
                             "points": []})
                continue
            m = re.match(r"^\d+\s+x:\s*([-\d.eE+]+)\s+y:\s*([-\d.eE+]+)", s)
            if m and objs:
                objs[-1]["points"].append((float(m.group(1)), float(m.group(2))))
        return [o for o in objs if o["points"]]

    def noncircular_surfaces(self):
        """Specified non-circular slip surfaces, as ``PolylineSurface`` objects.

        A specified non-circular surface is stored the same way the water table
        and the tension crack are: a named object with a ``vertices: [ids]``
        list.  The encoding below was inferred from those sections; it has not
        yet been confirmed against a file that carries one (the verification set
        was read from a network share that went offline mid-session).
        """
        from .geometry import PolylineSurface

        out = []
        for section in ("surfaces", "noncircular surfaces", "non-circular surfaces",
                        "slip surfaces"):
            for line in self.raw_sections.get(section, []):
                st = line.strip()
                m = re.search(r"vertices:\s*\[([^\]]+)\]", st)
                if not m:
                    continue
                try:
                    ids = [int(v.strip()) for v in m.group(1).split(",")]
                    pts = [self.vertices[i] for i in ids if i in self.vertices]
                except ValueError:
                    continue
                if len(pts) < 2:
                    continue
                arr = np.array(pts, dtype=float)
                arr = arr[np.argsort(arr[:, 0])]
                if np.any(np.diff(arr[:, 0]) <= 0.0):
                    continue
                out.append(PolylineSurface(arr))
        return out

    def supports(self):
        """Reinforcement elements as :class:`brink.reinforcement.Support`.

        Slide stores the element geometry in ``anchors`` and its capacities in
        ``anchor types``; the two are joined here by the type name.  Element
        types observed in the verification set: 2 = grouted tieback,
        3 = soil nail, 4 = geosynthetic, 6 = micro-pile.
        """
        from .reinforcement import Support

        # ---- type table
        types: dict[str, dict] = {}
        for line in self.raw_sections.get("anchor types", []):
            st = line.strip()
            if not st or "=" not in st:
                continue
            name, rest = st.split("=", 1)
            types[name.strip()] = _kv(rest)

        def num(d, key, default=None):
            v = d.get(key)
            if v in (None, ""):
                return default
            try:
                return float(v)
            except ValueError:
                return default

        kind_of = {2: "anchor", 3: "nail", 4: "geotextile", 6: "pile"}

        out = []
        for line in self.raw_sections.get("anchors", []):
            st = line.strip()
            if not st:
                continue
            d = _kv(st)
            if not {"x1", "y1", "x2", "y2"} <= set(d):
                continue
            t = types.get(d.get("material", ""), {})
            code = int(num(t, "type", 3) or 3)
            kind = kind_of.get(code, "nail")
            spacing = num(t, "sp", 1.0) or 1.0
            geo = {}
            if kind == "geotextile":
                tensile = num(t, "ts", 0.0) or 0.0
                plate = num(t, "conn_strength", float("inf"))
                bond = 0.0
                # anchorage codes 1-4 in the help's order (None, Slope Face,
                # Embedded End, Both Ends); 1 = None is fixed by the manual
                # (#031: "the geosynthetic is not anchored", anch: 1).
                # po_type 0 = friction angle & adhesion (linear); other
                # pullout input types are not implemented (refused).
                anch = {1: "none", 2: "face", 3: "embedded", 4: "both"}.get(
                    int(num(t, "anch", 2) or 2), f"anch {num(t, 'anch', 2)}")
                po_type = int(num(t, "po_type", 0) or 0)
                geo = dict(anchorage=anch, adhesion=num(t, "po_adh", 0.0) or 0.0,
                           interface_phi=(num(t, "po_fric", 0.0) or 0.0) if po_type == 0 else None,
                           coverage=num(t, "cov_perc", 100.0) or 100.0)
                if po_type != 0:
                    geo["anchorage"] = f"pullout type {po_type}"
            elif kind == "pile":
                tensile = 0.0
                plate = float("inf")
                bond = 0.0
            else:
                tensile = num(t, "cap", 0.0) or 0.0
                plate = num(t, "pc", float("inf"))
                bond = num(t, "bs", 0.0) or 0.0
            # grouted tieback: bond length measured from the END of the
            # tieback (Slide2 help, Grouted Tieback); ``bt`` 0 = length,
            # 1 = percentage of the tieback length (assumed reading of bt)
            bond_length = float("inf")
            if kind == "anchor" and num(t, "bl", None) is not None:
                bl = float(num(t, "bl", 0.0))
                if (num(t, "bt", 0.0) or 0.0) == 1.0:
                    L = float(np.hypot(float(d["x2"]) - float(d["x1"]),
                                       float(d["y2"]) - float(d["y1"])))
                    bl = bl / 100.0 * L
                bond_length = bl if bl > 0 else float("inf")
            else:
                bond_length = float("inf")
            pile = {}
            if kind == "pile":
                # Pile failure modes (Slide2 help, "Pile / Micro Pile": Shear,
                # Ito & Matsui, EFW).  ``pile_failure`` 0 = shear (every
                # micro-pile file verified until 8 Dec 2026), 1 = Ito & Matsui
                # (#106, Cai & Ugai 2000), 2 = EFW (the help's order; no
                # verification file uses it).  ``pile_diam``, ``efp`` (fluid
                # unit weight), ``top_pressure`` (constant pressure at the
                # top).  ``loc_flag``: location of the force, 0 = slip-surface
                # intersection, 1 = centroid of the pressure diagram: ASSUMED
                # reading (the help lists the two in this order), to be
                # checked against #106.
                code_pf = int(num(t, "pile_failure", 0) or 0)
                loc = int(num(t, "loc_flag", 0) or 0)
                pile = dict(
                    pile_mode={0: "shear", 1: "ito_matsui", 2: "efw"}.get(
                        code_pf, f"pile_failure {code_pf}"),
                    pile_diameter=num(t, "pile_diam", 0.0) or 0.0,
                    efw=num(t, "efp", 0.0) or 0.0,
                    top_pressure=num(t, "top_pressure", 0.0) or 0.0,
                    force_location={0: "intersection", 1: "centroid"}.get(
                        loc, f"loc_flag {loc}"))
            out.append(Support(
                head=(float(d["x1"]), float(d["y1"])),
                tip=(float(d["x2"]), float(d["y2"])),
                kind=kind,
                tensile=tensile,
                plate=plate,
                bond=bond,
                bond_length=bond_length,
                shear=num(t, "mpss", 0.0) or 0.0,
                pile_direction=int(num(t, "mpforcedirection", 0) or 0),
                spacing=spacing,
                active=(num(t, "fa", 1.0) == 0.0),
                name=d.get("material", ""),
                **geo,
                **pile,
                orientation={1: "parallel", 2: "tangent", 3: "bisector"}.get(
                    int(num(t, "fo_flag", 1) or 1), f"fo_flag {int(num(t, 'fo_flag', 1) or 1)}"),
            ))
        return out


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def _first_value(text: str, key: str, default: float) -> float:
    m = re.search(rf"^\s*{key}:\s*([-\d.eE+]+)", text, re.M)
    return float(m.group(1)) if m else default


def read_slim(path: str) -> SlimModel:
    text = _read_text(path)
    sec = _sections(text)

    # Every model-level setting lives under the "model description" section;
    # the lines before the first section header carry nothing.
    desc: dict[str, str] = {}
    for line in sec.get("model description", []):
        desc.update(_kv(line))
    if not desc:
        raise ValueError(f"{path}: no 'model description' section found")

    def _get(key, default=None):
        return desc.get(key, default)

    # ---- materials
    materials: dict[str, SlimMaterial] = {}
    for line in sec.get("material types", []):
        s = line.strip()
        if not s or "=" not in s:
            continue
        name, rest = s.split("=", 1)
        name = name.strip()
        d = _kv(rest)
        if not d:
            continue
        materials[name] = SlimMaterial(
            name=name,
            c=float(d.get("c", 0.0) or 0.0),
            phi=float(d.get("phi", 0.0) or 0.0),
            gamma=float(d.get("uw", 0.0) or 0.0),
            ru=float(d.get("withru", 0.0) or 0.0),
            with_ru=float(d.get("withru", 0.0) or 0.0) > 0.0,
            rapid_drawdown=float(d.get("rd_undrained", 0.0) or 0.0) > 0.0,
            rd_cr=float(d.get("rd_cr", 0.0) or 0.0),
            gamma_sat=float(d["uwbwt"]) if d.get("uwbwt") not in (None, "") else None,
            raw=d,
        )

    # ---- vertices
    vertices: dict[int, tuple[float, float]] = {}
    for line in sec.get("vertices", []):
        s = line.strip()
        m = re.match(r"^(\d+)\s+x:\s*([-\d.eE+]+)\s+y:\s*([-\d.eE+]+)", s)
        if m:
            vertices[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))

    # ---- cells
    cells: list[tuple[tuple[int, int, int], str]] = []
    for line in sec.get("cells", []):
        s = line.strip()
        m = re.match(r"^\d+\s+vertices:\s*\[([^\]]+)\]\s*material:\s*(\S+)", s)
        if m:
            ids = tuple(int(v.strip()) for v in m.group(1).split(","))
            cells.append((ids, m.group(2)))

    # ---- slope / exterior rings
    def _ring(section: str) -> list[int]:
        for line in sec.get(section, []):
            m = re.search(r"vertices:\s*\[([^\]]+)\]", line)
            if m:
                return [int(v.strip()) for v in m.group(1).split(",")]
        return []

    exterior = _ring("exterior")

    # ---- analysis settings
    slices = 25
    for line in sec.get("circular analysis", []):
        m = re.search(r"slices:\s*(\d+)", line)
        if m:
            slices = int(m.group(1))

    # ---- water table / piezo / crack polylines (vertex ids)
    def _polyline(section: str) -> list[int]:
        for line in sec.get(section, []):
            m = re.search(r"vertices:\s*\[([^\]]+)\]", line)
            if m:
                return [int(v.strip()) for v in m.group(1).split(",")]
        return []

    water_table = _polyline("water table")
    piezo = _polyline("piezos")
    crack = _polyline("tension crack")

    # ---- pore pressure grid (point list)
    pps: list[tuple[float, float, float]] = []
    for line in sec.get("pore pressures", []):
        m = re.search(r"x:\s*([-\d.eE+]+)\s+y:\s*([-\d.eE+]+)\s+v:\s*([-\d.eE+]+)", line)
        if m:
            pps.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))

    # ---- search grids
    grids: list[dict] = []
    for line in sec.get("grids", []):
        d = _kv(line)
        if "x1" in d and "nx" in d:
            grids.append({
                "x1": float(d["x1"]), "y1": float(d["y1"]),
                "x2": float(d["x2"]), "y2": float(d["y2"]),
                "nx": int(float(d["nx"])), "ny": int(float(d["ny"])),
            })
    rinc = 10
    for line in sec.get("grid search", []):
        m = re.search(r"rinc:\s*(\d+)", line)
        if m:
            rinc = int(m.group(1))

    # ---- specified circles
    # Slide stores a prescribed circle in the ``centers`` section as
    # ``x: .. y: .. r: ..``; some layouts use ``surfaces`` with xc/yc.  Both are
    # read, because a prescribed circle is an exact input and must never be
    # replaced by a search.
    circles: list[tuple[float, float, float]] = []
    for line in sec.get("centers", []):
        d = _kv(line)
        if "x" in d and "y" in d and "r" in d:
            try:
                circles.append((float(d["x"]), float(d["y"]), float(d["r"])))
            except ValueError:
                pass
    for line in sec.get("surfaces", []):
        d = _kv(line)
        if "xc" in d and "yc" in d and "r" in d:
            try:
                circles.append((float(d["xc"]), float(d["yc"]), float(d["r"])))
            except ValueError:
                pass

    # ---- seismic
    # horizontal (``seismic``) and vertical (``seismicv``) coefficients.
    # Until 12 Dec 2026 the larger of the two was taken as the horizontal
    # one, which would have applied a vertical coefficient horizontally; no
    # verification model has a vertical one.  It is now kept apart (kv).
    seismic = kv = 0.0
    try:
        seismic = abs(float(_get("seismic", 0.0) or 0.0))
    except ValueError:
        pass
    try:
        kv = float(_get("seismicv", 0.0) or 0.0)
    except ValueError:
        pass

    name = os.path.basename(path)
    return SlimModel(
        path=path,
        name=re.sub(r"\.(slim|slmd)$", "", name),
        units=str(_get("units", "metric")),
        # gammaw is stored outside "model description" (in the section
        # that follows it); read it wherever it is (7 Dec 2026: Sarma #005
        # has gammaw 1, every other verification file 9.81 or 62.4)
        gammaw=float(_get("gammaw", None) or _first_value(text, "gammaw", 9.81)),
        direction=str(_get("direction", "")),  # "" = not stated: use the geometry
        tolerance=float(_get("tolerance", 1e-4) or 1e-4),
        max_iter=int(float(_get("maxiter", 50) or 50)),
        vertices=vertices,
        cells=cells,
        exterior=exterior,
        materials=materials,
        slices=slices,
        water_table=water_table,
        piezo=piezo,
        crack_vertices=crack,
        pore_pressures=pps,
        grids=grids,
        rinc=rinc,
        specified_circles=circles,
        seismic=seismic,
        kh=seismic,
        kv=kv,
        raw_sections=sec,
    )


def list_models(directory: str, scenarios: bool = True) -> list[str]:
    """Every ``.slim`` file in ``directory``, sorted by problem number, and
    (``scenarios``) every scenario of every ``.slmd`` file as a virtual path
    (see :func:`scenario_path`; since 8 Dec 2026)."""
    names = [f for f in os.listdir(directory) if f.lower().endswith(".slim")]
    paths = [os.path.join(directory, f) for f in names]
    if scenarios:
        for f in os.listdir(directory):
            if f.lower().endswith(".slmd") and not _SLMD_VIRTUAL_RE.match(f):
                p = os.path.join(directory, f)
                paths += [scenario_path(p, a, b) for a, b, _ in slmd_scenarios(p)]

    def key(p):
        f = os.path.basename(p)
        m = re.search(r"#(\d+)", f)
        return (int(m.group(1)) if m else 0, f)

    return sorted(paths, key=key)


def piezo_lines(model: SlimModel) -> dict[int, list[tuple[float, float]]]:
    """Every piezometric line of the model, by its ID number (the number the
    materials refer to), as a list of points.  ``SlimModel.piezo`` holds the
    first line only (kept for compatibility)."""
    out: dict[int, list[tuple[float, float]]] = {}
    for line in model.raw_sections.get("piezos", []):
        m = re.search(r"vertices:\s*\[([^\]]+)\].*?\bid:\s*(\d+)", line)
        if m:
            ids = [int(v.strip()) for v in m.group(1).split(",")]
            out[int(m.group(2))] = [model.vertices[i] for i in ids]
    return out


def water_method(model: SlimModel) -> str:
    """Groundwater method of the model (``water:`` in the model description):
    'hu' = Water Surfaces (water table / piezometric lines with Hu), 'ru',
    'groundwater' (finite-element seepage), 'pore pressure', 'total head' ..."""
    for line in model.raw_sections.get("model description", []):
        s = line.strip()
        if s.startswith("water:"):
            return s.split(":", 1)[1].strip().lower()
    return ""
