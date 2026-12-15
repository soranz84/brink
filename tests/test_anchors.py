"""Anchors in brink's input (format 0.6, 15 Dec 2026).

The engine's grouted anchor (brink.reinforcement, kind "anchor") is verified
through the Slide batch; here: Slide2 Verification #85 re-encoded in this
format reproduces the batch's values on the same circles (active and
passive), the capacity modes (tensile, plate, bond from the tip, end
anchored), the validation messages, the GeoStudio reader's anchors and the
figure."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from brink import analysis, gsz, model
from verification.anchors_native import vp085

#: the verification batch's Bishop circles of #85 (ft) and its values there
#: (results/slim/batch.json, 15 Dec 2026; published 1.531 and 1.324)
CIRCLES = {"active": ((16.980786987129054, 34.459018995567824), 24.455403096936323, 1.5315993249099784),
           "passive": ((16.33213060724826, 34.37609582417235), 24.373508902020788, 1.3227961832703368)}


@pytest.mark.parametrize("app", ["active", "passive"])
def test_problem_85_reproduces_the_batch(app):
    c, R, f_batch = CIRCLES[app]
    r = analysis.run(model.load(vp085(app, c, R)))["results"]["bishop"]
    assert r["converged"]
    assert r["factor_of_safety"] == pytest.approx(f_batch, rel=1e-7)
    sf = r["critical_surface"]["support_forces"]
    assert len(sf) == 1 and sf[0]["force_kN_per_m"] == pytest.approx(9000 * 0.0145939029, rel=1e-6)


def _base(**anchor):
    c, R, _ = CIRCLES["active"]
    d = vp085("active", c, R)
    d["supports"][0].update(anchor)
    for k in [k for k, v in anchor.items() if v is None]:
        del d["supports"][0][k]
    return d


def _force(d):
    r = analysis.run(model.load(d))["results"]["bishop"]
    sf = r["critical_surface"]["support_forces"]
    return (sf[0]["force_kN_per_m"], sf[0]["governed_by"]) if sf else (0.0, None)


def test_capacity_modes():
    ft = 0.3048
    # tensile governs
    f, mode = _force(_base(tensile_capacity=10.0))
    assert mode == "tensile" and f == pytest.approx(10.0 / ft)
    # plate governs
    f, mode = _force(_base(plate_capacity=5.0))
    assert mode == "plate" and f == pytest.approx(5.0 / ft)
    # bond over a bonded length shorter than the part beyond the surface
    f, mode = _force(_base(bond_strength=2.0, bond_length=1.0))
    assert mode == "pullout" and f == pytest.approx(2.0 * 1.0 / ft)
    # end-anchored: no bond, min(tensile, plate)
    f, mode = _force(_base(bond_strength=None, bond_length=None, tensile_capacity=30.0,
                           plate_capacity=None))
    assert mode == "tensile" and f == pytest.approx(30.0 / ft)


def test_active_and_passive_differ():
    c, R, _ = CIRCLES["active"]
    fa = analysis.run(model.load(vp085("active", c, R)))["results"]["bishop"]["factor_of_safety"]
    fp = analysis.run(model.load(vp085("passive", c, R)))["results"]["bishop"]["factor_of_safety"]
    assert abs(fa - fp) > 0.01


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def test_anchor_checks():
    d = _base()
    d["brink"] = "0.5"
    assert any(i.path == "brink" and "anchors" in i.message for i in _issues(d))
    assert any(i.path == "supports/0" and "go together" in i.message
               for i in _issues(_base(bond_length=None)))
    assert any(i.path == "supports/0/bond_length" for i in _issues(_base(bond_length=20.0)))
    d = _base()
    del d["supports"][0]["application"]
    assert _issues(d)
    d = _base()
    d["supports"][0]["head"] = [6.0, 9.0]
    assert any(i.path == "supports/0/head" and "anchor head" in i.message for i in _issues(d))
    d = _base()
    d["supports"][0]["type"] = "tieback"
    assert any("soil_nail, anchor" in i.hint for i in _issues(d))


def test_anchor_in_table_and_figure(tmp_path):
    from brink import plot, tables
    c, R, _ = CIRCLES["passive"]
    m = model.load(vp085("passive", c, R))
    r = analysis.run(m)
    assert "Support forces on the critical surface" in tables.nails_table(r)
    plot.model_figure(m, tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 0


def _el(xml: str):
    import xml.etree.ElementTree as ET
    return ET.fromstring(xml)


class _An:
    def __init__(self, reinf_xml):
        self.xml = _el(f"<GSIData><Reinforcements>{reinf_xml}</Reinforcements></GSIData>")


ANCHOR = ("<Reinforcement><Name>A</Name><ID>1</ID><Spacing>2</Spacing><BondLength>3</BondLength>"
          "<BondDiameter>0.31831</BondDiameter><PulloutReductionFactor>1.5</PulloutReductionFactor>"
          "<ReinforcementForceReductionFactor>2</ReinforcementForceReductionFactor>"
          "<TensileCapacity>2000</TensileCapacity><PulloutResistance>300</PulloutResistance>{extra}"
          "</Reinforcement>")
GROUND = [[0.0, 15.0], [20.0, 15.0], [20.000001, 5.0], [30.0, 5.0]]
DPS = [(20.0, 12.0), (12.5, 9.0)]
LINES = '<x><ReinforcementLines><ReinforcementLine ID="1" Reinforcement="1" Point1Id="1" Point2Id="2" /></ReinforcementLines></x>'


def test_geostudio_concentrated_anchor():
    """'Reinforcement with Anchors' 2: a concentrated, not F-dependent anchor
    becomes an active anchor with SLOPE/W's factored capacities; the other
    options are refused."""
    r = []
    out = gsz._reinforcement(_An(ANCHOR.format(extra="<ForceDistribution>Concentrated</ForceDistribution>")),
                             _el(LINES), DPS, GROUND, r)
    assert not r and len(out) == 1
    a = out[0]
    assert a["head"] == [20.0, 12.0] and a["_tip"] == [12.5, 9.0]
    assert a["inclination"] == pytest.approx(np.degrees(np.arctan(3 / 7.5)))
    assert a["tensile_capacity"] == 1000.0 and a["application"] == "active"
    assert a["bond_strength"] == pytest.approx(300 * np.pi * 0.31831 / 1.5)
    assert a["bond_length"] == 3.0 and a["spacing"] == 2.0
    for extra, why in (("", "distributed"),
                       ("<ForceDistribution>Concentrated</ForceDistribution><FofSDependent>true"
                        "</FofSDependent>", "factor of safety"),
                       ("<ForceDistribution>Concentrated</ForceDistribution><ShearForce>50"
                        "</ShearForce>", "shear")):
        r = []
        assert gsz._reinforcement(_An(ANCHOR.format(extra=extra)), _el(LINES), DPS, GROUND, r) == []
        assert why in r[0]
