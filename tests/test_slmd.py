"""Reader for Slide's multi-scenario .slmd archives (brink.slim; 8 Dec 2026).

The Rocscience files are not redistributed, so the archive is synthesised
here in the observed layout: a .slmm master list, one .slsc per scenario
(complete model text, but material lines with per-scenario keys only) and a
shared .slsp (material strengths, support types)."""
import os
import zipfile

import pytest

from brink import slim

SLMM = '''Slide Multi Doc File:
  version: 9.008
data start:
  num_models: 1
  model_1 start:
    model_name: "Group A"
    num_scenarios: 2
    scenario_1 start:
      sc_id: "{S1}"
      sc_name: "Master Scenario"
      sc_filename: "{S1}.slsc"
    scenario_1 end:
    scenario_2 start:
      sc_id: "{S2}"
      sc_name: "D1/D3=2"
      sc_filename: "{S2}.slsc"
    scenario_2 end:
'''
SLSC = '''model description:
  version: 9.010
  units: metric
  direction: left to right
  tolerance: 0.005
  maxiter: 75

material types:
  soil1 = water: 1 wtable: 0, hutype: 0 withru: 0

vertices:
  1 x: 0 y: 0
  2 x: 10 y: 0
  3 x: 10 y: 5

cells:
  1 vertices: [1,2,3] material: soil1

anchors:
{anchors}
'''
SLSP = '''shared model description:
  version: 9.008

material types:
  soil1 = type: 0 water: 1 wtable: 1 c: 12.5 phi: 31 uw: 19.5

anchor types:
  anchor1 = type: 6 fa: 1 sp: 1.6 mpss: 20 pile_failure: 1
'''


@pytest.fixture
def slmd(tmp_path):
    p = tmp_path / "slope stability #106.slmd"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("x.slmm", SLMM)
        z.writestr("{S1}.slsc", SLSC.format(anchors=""))
        z.writestr("{S2}.slsc", SLSC.format(anchors="  1 x1: 5 y1: 5 x2: 5 y2: 0  material: anchor1"))
        z.writestr("x.slsp", SLSP)
    return str(p)


def test_scenarios_are_listed_as_virtual_files(slmd):
    sc = slim.slmd_scenarios(slmd)
    assert [(a, b) for a, b, _ in sc] == [("Group A", "Master Scenario"), ("Group A", "D1/D3=2")]
    names = [os.path.basename(f) for f in slim.list_models(os.path.dirname(slmd))]
    # '/' is not allowed in a file name and becomes '-'
    assert names == ["slope stability #106 [Group A - D1-D3=2].slmd",
                     "slope stability #106 [Group A - Master Scenario].slmd"]


def test_scenario_materials_take_strength_from_the_shared_file(slmd):
    m = slim.read_slim(slim.scenario_path(slmd, "Group A", "Master Scenario"))
    s = m.materials["soil1"]
    assert (s.c, s.phi, s.gamma) == (12.5, 31.0, 19.5)
    # the scenario's own keys win (wtable 0 here, 1 in the shared file) and
    # its stray comma is dropped
    assert s.raw["wtable"] == "0"
    assert m.name == "slope stability #106 [Group A - Master Scenario]"


def test_supports_join_scenario_elements_and_shared_types(slmd):
    m0 = slim.read_slim(slim.scenario_path(slmd, "Group A", "Master Scenario"))
    m1 = slim.read_slim(slim.scenario_path(slmd, "Group A", "D1/D3=2"))
    assert m0.supports() == []
    (s,) = m1.supports()
    assert s.kind == "pile" and s.spacing == 1.6


def test_the_archive_itself_is_refused_with_the_scenario_names(slmd):
    with pytest.raises(ValueError, match="Master Scenario"):
        slim.read_slim(slmd)
