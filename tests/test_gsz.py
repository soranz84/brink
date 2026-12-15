"""brink.gsz: the GeoStudio (.gsz) reader, on a small synthetic file written
here (the project's own numbers; no GeoStudio file is part of the
repository).  The file mimics the conventions observed in the GeoStudio
2023.1 examples: zero attributes left out, data points addressed by position
(with unreliable Number attributes), slices listed from right to left, the
'Parent' option without a parent analysis."""
from __future__ import annotations

import math
import zipfile

import numpy as np
import pytest

from brink import gsz

XC, YC, R = 24.0, 22.0, 18.0
PIEZO = [(-1.0, 8.0), (12.0, 8.0), (28.0, 3.0), (42.0, 3.0)]
GROUND = [(0.0, 12.0), (10.0, 12.0), (28.0, 3.0), (40.0, 3.0)]
GW = 9.807


def _ground_y(x):
    return float(np.interp(x, [p[0] for p in GROUND], [p[1] for p in GROUND]))


def _circle_y(x):
    return YC - math.sqrt(R * R - (x - XC) ** 2)


def _ends():
    """Where the circle cuts the ground (bisection on each side)."""
    def root(a, b):
        fa = _circle_y(a) - _ground_y(a)
        for _ in range(200):
            m = 0.5 * (a + b)
            fm = _circle_y(m) - _ground_y(m)
            if (fm > 0) == (fa > 0):
                a, fa = m, fm
            else:
                b = m
        return 0.5 * (a + b)
    return root(XC - R + 1e-9, XC), root(XC, 40.0)


def _xml(phi_b: float = 0.0, method: str = "Bishop") -> str:
    # point 1 has no Y attribute (zero), as GeoStudio writes it
    pts = "".join(f'<Point ID="{i}" X="{x:g}"{"" if y == 0 else f" Y={chr(34)}{y:g}{chr(34)}"} />'
                  for i, (x, y) in enumerate([(0, 0), (0, 12), (10, 12), (28, 3), (40, 3), (40, 0)], 1))
    dps = "".join(f'<DataPoint Number="{n}" X="{x:g}" Y="{y:g}" />'
                  for n, (x, y) in zip([1, 2, 7, 7], PIEZO))           # unreliable numbers
    phib = f"<UnsatPhiB>{phi_b:g}</UnsatPhiB>" if phi_b else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<GSIData Version="11.05">
  <Analyses Len="1"><Analysis><ID>1</ID><Name>A1</Name><Kind>SLOPE/W</Kind>
    <Method>{method}</Method><GeometryId>1</GeometryId></Analysis></Analyses>
  <Contexts Len="1"><Context><AnalysisID>1</AnalysisID><GeometryUsesMaterials Len="1">
    <GeometryUsesMaterial ID="Regions-1" Entry="1" /></GeometryUsesMaterials></Context></Contexts>
  <Geometries Len="1"><Geometry><Name>G</Name><Points Len="6">{pts}</Points>
    <Regions Len="1"><Region><ID>1</ID><PointIDs>1,2,3,4,5,6</PointIDs></Region></Regions>
  </Geometry></Geometries>
  <Materials Len="1"><Material><ID>1</ID><Name>Soil</Name><SlopeModel>MohrCoulomb</SlopeModel>
    <StressStrain><UnitWeight>19</UnitWeight><CohesionPrime>6</CohesionPrime>
    <PhiPrime>28</PhiPrime>{phib}</StressStrain></Material></Materials>
  <StabilityItems Len="1"><StabilityItem><AnalysisID>1</AnalysisID><Entry>
    <InitialInputInfo><Option>Parent</Option></InitialInputInfo>
    <DataPoints Len="4">{dps}</DataPoints>
    <SlipSurface><Option>GridAndRadius</Option></SlipSurface>
    <Seismic Horizontal="0.05" Vertical="" />
    <PiezometricSurfaces Len="1"><PiezometricSurface><ID>1</ID><DataPoints Len="4">
      <DataPoint>1</DataPoint><DataPoint>2</DataPoint><DataPoint>3</DataPoint><DataPoint>4</DataPoint>
    </DataPoints></PiezometricSurface></PiezometricSurfaces>
    <MaterialUsesPiezs Len="1"><MaterialUsesPiez ID="1" UsesID="1" /></MaterialUsesPiezs>
  </Entry></StabilityItem></StabilityItems>
  <WaterItems Len="1"><WaterItem><AnalysisID>1</AnalysisID><Entry>
    <ResultInputInfo><Option>PiezoSurface</Option></ResultInputInfo>
    <UnitWaterWeight>{GW}</UnitWaterWeight></Entry></WaterItem></WaterItems>
</GSIData>"""


def _columns(n: int = 8, right_to_left: bool = False) -> str:
    """GeoStudio's slice table: listed left to right for a mass moving toward
    +x (this slope), right to left for one moving toward -x."""
    x0, x1 = _ends()
    e = np.linspace(x0, x1, n + 1)
    head = ("ColumnNum,X,Y,GroundSurfaceY,ColumnWidth,BotAlphaX,ColumnWeight,PoreWaterPressure,"
            "SuctionStrength,XLeft,XRight,YBackBotLeft,YBackBotRight\n")
    rows = []
    for i in (reversed(range(n)) if right_to_left else range(n)):
        a, b = e[i], e[i + 1]
        ya, yb = _circle_y(a), _circle_y(b)
        xm, ym = 0.5 * (a + b), 0.5 * (ya + yb)
        wt = float(np.interp(xm, [p[0] for p in PIEZO], [p[1] for p in PIEZO]))
        u = GW * (wt - ym)                         # negative above the line, as GeoStudio
        rows.append(f"{n - i},{xm},{ym},{_ground_y(xm)},{b - a},{math.atan2(yb - ya, b - a)},"
                    f"1,{u},0,{a},{b},{ya},{yb}")
    return head + "\n".join(rows) + "\n"


def _write(tmp_path, right_to_left: bool = False, **kw) -> str:
    p = tmp_path / "synthetic.gsz"
    lam_rows = "LambdaEntryNum,LambdaX,FOSByForce,FOSByMoment\n1,0,1.2,1.3\n"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("synthetic.xml", _xml(**kw))
        z.writestr("A1/001/slip_surface.csv",
                   "SlipNum,SlipFOS,SlipCenterX,SlipCenterY,SlipRadiusX,LambdaX\n"
                   f"1,1.9,{XC + 3},{YC},{R},0\n2,1.31,{XC},{YC},{R},0\n")
        z.writestr("A1/001/column_2.csv", _columns(right_to_left=right_to_left))
        z.writestr("A1/001/lambdafos_2.csv", lam_rows)
    return str(p)


def test_reads_critical_slip_and_conventions(tmp_path):
    title, ans = gsz.read(_write(tmp_path, right_to_left=True))
    assert title == "synthetic" and len(ans) == 1
    c = ans[0].critical
    # slip 1 has the higher F and no stored slices; slip 2 is the critical one
    assert c.number == 2 and c.fos == pytest.approx(1.31)
    assert c.circular and c.center == (XC, YC) and c.radius == R
    xs = [p[0] for p in c.base]
    assert xs == sorted(xs) and len(xs) == 9       # right-to-left slices sorted
    assert c.lambda_fos[0]["FOSByMoment"] == pytest.approx(1.3)


def test_to_model(tmp_path):
    _, ans = gsz.read(_write(tmp_path))
    m = gsz.to_model(ans[0])
    assert m["brink"] == "0.6" and m["analysis"]["methods"] == ["bishop"]
    assert m["analysis"]["failure_direction"] == "left_to_right"
    assert m["geometry"]["ground_surface"] == [[0.0, 12.0], [10.0, 12.0], [28.0, 3.0], [40.0, 3.0]]
    assert m["geometry"]["base_y"] == 0.0           # the point without a Y attribute
    assert m["materials"] == {"Soil": {"unit_weight": 19.0, "cohesion": 6.0, "friction_angle": 28.0}}
    # data points by position, not by their Number attributes
    assert m["water"]["water_table"] == [list(p) for p in PIEZO]
    assert m["water"]["unit_weight_water"] == GW
    assert m["seismic"] == {"kh": 0.05}
    assert m["analysis"]["surface"] == {"type": "circle", "center": [XC, YC], "radius": R}
    chk = gsz.input_check(m, ans[0].critical)
    assert chk["max_pore_pressure_diff_kpa"] < 1e-9 and chk["max_ground_diff_m"] < 1e-9


def test_unsupported_features_are_listed_not_dropped(tmp_path):
    _, ans = gsz.read(_write(tmp_path, phi_b=15.0, method="Janbu"))
    with pytest.raises(gsz.UnsupportedGsz) as ex:
        gsz.to_model(ans[0])
    reasons = " ".join(ex.value.reasons)
    assert "method Janbu" in reasons and "phi_b 15" in reasons


def test_failure_direction_from_the_slice_order(tmp_path):
    _, ans = gsz.read(_write(tmp_path, right_to_left=True))
    assert gsz.to_model(ans[0])["analysis"]["failure_direction"] == "right_to_left"


def _el(xml: str):
    import xml.etree.ElementTree as ET
    return ET.fromstring(xml)


def test_point_load_direction():
    """GeoStudio's Direction is where the load comes from: 90 pushes down,
    none (0) pushes toward -x (see gsz._point_load)."""
    dps = [(30.0, 13.333)]
    down = gsz._point_load(_el('<LineLoadPoint><ID>1</ID><LineLoad Value="100" Direction="90" />'
                               '</LineLoadPoint>'), dps)
    assert down == {"type": "point", "point": [30.0, 13.333], "magnitude": 100.0, "direction": 270.0}
    left = gsz._point_load(_el('<LineLoadPoint><ID>1</ID><LineLoad Value="334" /></LineLoadPoint>'), dps)
    assert left["direction"] == 180.0


def _surcharge(ids, gamma, direction=""):
    d = f"<Direction>{direction}</Direction>" if direction else ""
    pts = "".join(f"<DataPoint>{i}</DataPoint>" for i in ids)
    return _el(f"<Surcharge><ID>1</ID><DataPoints>{pts}</DataPoints><Pressure>{gamma}</Pressure>{d}"
               f"</Surcharge>")


def test_vertical_surcharge_is_unit_weight_times_height():
    """'Surcharge Loads' 2 of the GeoStudio examples: a triangle (16, 25) -
    (22, 30) - (28.5, 25) on flat ground at 25 m with unit weight 20; the
    slice 20.95-22.00 m carries 20 x 4.5625 x 1.05 = 95.81 kN/m."""
    ground = [[5.0, 25.0], [30.0, 25.0], [54.0, 13.0], [70.0, 13.0]]
    dps = [(16.0, 25.0), (22.0, 30.0), (28.5, 25.0)]
    reasons = []
    loads = gsz._surcharge_loads(_surcharge([1, 2, 3], 20), dps, ground, reasons)
    assert not reasons and len(loads) == 2
    assert loads[0] == {"type": "distributed", "points": [[16.0, 25.0], [22.0, 25.0]],
                        "intensity": [0.0, 100.0], "direction": 270.0}
    from brink.loads import DistributedLoad
    d = DistributedLoad(16.0, 25.0, 22.0, 25.0, 0.0, 100.0)
    a, b = 20.95, 22.0
    assert float(d.intensity(np.array([0.5 * (a + b)]))[0]) * (b - a) == pytest.approx(95.8125)


def test_normal_surcharge_on_sloping_ground():
    """'Material Model Mohr Coulomb' 2: a level line at 12 m over ground
    rising at tan(a) = 0.5, unit weight 9.807, Direction Normal.  GeoStudio's
    slice 13.2-14.0 m (mean height 0.2 m) carries 1.569 kN/m vertically and
    0.785 kN/m horizontally (into the slope); brink's load per horizontal
    metre is gamma h / cos(a) along the inward normal."""
    ground = [[0.0, 5.0], [14.0, 12.0], [20.0, 12.0]]
    reasons = []
    loads = gsz._surcharge_loads(_surcharge([1, 2], 9.807, "Normal"), [(0.0, 12.0), (14.0, 12.0)],
                                 ground, reasons)
    assert not reasons and len(loads) == 1
    from brink.loads import DistributedLoad
    ld = loads[0]
    (x1, y1), (x2, y2) = ld["points"]
    d = DistributedLoad(x1, y1, x2, y2, *ld["intensity"], ld["direction"])
    a, b = 13.2, 14.0
    F = float(d.intensity(np.array([0.5 * (a + b)]))[0]) * (b - a)
    ux, uy = d.unit()
    assert -F * uy == pytest.approx(1.56912, rel=1e-5)
    assert F * ux == pytest.approx(0.78456, rel=1e-5)


def test_tension_crack_options():
    """Line: the zone's bottom; PctFilledWithWater: fraction of the depth
    (1 full); no TensionOption: no crack (also with stored data points);
    Angle: refused; the crack's water unit weight is kept when the analysis
    has no pore water, refused when it differs from the analysis' own."""
    dps = [(8.5, 18.0), (22.5, 18.0)]
    pts = "<DataPoints><DataPoint>2</DataPoint><DataPoint>1</DataPoint></DataPoints>"
    r = []
    tc = gsz._tension_crack(_el(f"<TensionCrack><TensionOption>Line</TensionOption>{pts}"
                                f"</TensionCrack>"), dps, 9.807, r)
    assert tc == {"line": [[8.5, 18.0], [22.5, 18.0]], "water": "dry"} and not r
    tc = gsz._tension_crack(_el(f"<TensionCrack><TensionOption>Line</TensionOption>"
                                f"<PctFilledWithWater>1</PctFilledWithWater><UnitWaterWeight>10"
                                f"</UnitWaterWeight>{pts}</TensionCrack>"), dps, 9.807, r,
                            has_pore_water=False)
    assert tc["water"] == "full" and tc["unit_weight_water"] == 10.0 and not r
    tc = gsz._tension_crack(_el(f"<TensionCrack><TensionOption>Line</TensionOption>"
                                f"<PctFilledWithWater>0.4</PctFilledWithWater>{pts}</TensionCrack>"),
                            dps, 9.807, r)
    assert tc["water"] == {"fraction": 0.4}
    assert gsz._tension_crack(_el(f"<TensionCrack>{pts}</TensionCrack>"), dps, 9.807, r) is None
    assert gsz._tension_crack(_el("<TensionCrack><UnitWaterWeight>10</UnitWaterWeight>"
                                  "</TensionCrack>"), dps, 9.807, r) is None
    assert not r
    gsz._tension_crack(_el("<TensionCrack><TensionOption>Angle</TensionOption><Angle>120</Angle>"
                           "</TensionCrack>"), dps, 9.807, r)
    gsz._tension_crack(_el(f"<TensionCrack><TensionOption>Line</TensionOption>"
                           f"<PctFilledWithWater>1</PctFilledWithWater><UnitWaterWeight>10"
                           f"</UnitWaterWeight>{pts}</TensionCrack>"), dps, 9.807, r)
    assert "option Angle" in r[0] and "unit weight 10" in r[1]


def test_partial_factors_are_not_converted(tmp_path):
    p = _write(tmp_path)
    with zipfile.ZipFile(p) as z:
        xml = z.read("synthetic.xml").decode()
    xml = xml.replace("</MaterialUsesPiezs>",
                      "</MaterialUsesPiezs><Control><DesignFactorID>1</DesignFactorID></Control>")
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("synthetic.xml", xml)
        z.writestr("A1/001/slip_surface.csv",
                   f"SlipNum,SlipFOS,SlipCenterX,SlipCenterY,SlipRadiusX,LambdaX\n2,1.31,{XC},{YC},{R},0\n")
        z.writestr("A1/001/column_2.csv", _columns())
    _, ans = gsz.read(p)
    with pytest.raises(gsz.UnsupportedGsz) as ex:
        gsz.to_model(ans[0])
    assert "partial (design) factors" in " ".join(ex.value.reasons)


def test_truncated_circle_becomes_polyline(tmp_path):
    # drop the last slice: SLOPE/W's mass then ends before the circle meets
    # the ground, and the comparison must take SLOPE/W's slice bases
    _, ans = gsz.read(_write(tmp_path))
    c = ans[0].critical
    c.columns = [r for r in c.columns if r["XRight"] < max(p[0] for p in c.base) - 1e-9]
    c.base = c.base[:-1]
    m = gsz.to_model(ans[0])
    assert c.truncated and m["analysis"]["surface"]["type"] == "polyline"
    assert m["analysis"]["axis"] == [XC, YC]
