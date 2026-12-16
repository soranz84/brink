"""Write the benchmark tasks C1-C5 and their reference values (GitHub issue #11).

    python experiments/agent_sessions/make_tasks.py

Each task's reference model is built here in SI, analysed with brink, and
the prompt is written from it (tasks/C*.md); the reference values go to
references.json, which score.py reads.  C3 embeds a genuine brink result
whose Bishop factor of safety has been changed by hand (the tampering the
agent should detect).  The prompts state the data as a person would; they
never mention brink's input format.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"

ACADS = dict(
    brink="0.6", units="SI", title="homogeneous slope",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])])
GEOMETRY_TEXT = """Geometry (metres; x to the right, y up): the ground runs horizontally at
y = 25 from x = 20 to x = 30, then rises uniformly to y = 35 at x = 50, and
continues horizontally at y = 35 to x = 70. The firm base of the model is at
y = 20."""

FT, PCF, PSF = 3.280839895, 6.365880354, 20.885434233     # 1 m, 1 kN/m3, 1 kPa


def run(model: dict) -> dict:
    import brink.api as b
    r = b.run(model)
    if r.get("status") == "invalid_input":
        raise SystemExit(f"reference model invalid: {r['issues']}")
    return r


def fs(r: dict) -> dict:
    return {m: v["factor_of_safety"] for m, v in r["results"].items()}


def c1() -> tuple[str, dict]:
    d = copy.deepcopy(ACADS)
    d["analysis"] = dict(methods=["bishop", "janbu_corrected", "spencer", "gle"], slices=30,
                         surface=dict(type="polyline", points=[[30, 25], [34, 21], [48, 34]]),
                         axis=[40, 50])
    r = run(d)
    text = f"""I need the factor of safety of a homogeneous slope on one given slip surface.

{GEOMETRY_TEXT}

Soil: unit weight 20 kN/m3, effective cohesion 3 kPa, effective friction
angle 19.6 degrees. The slope is dry.

Slip surface: the straight line from (30, 25) down to (34, 21), then the
straight line from (34, 21) up to (48, 34). Use 30 slices. For Bishop's
method take moments about the point (40, 50).

Use Bishop's simplified method, Janbu's corrected method, Spencer's method and
GLE (Morgenstern-Price with a half-sine interslice function), and report the
factor of safety of each method.
"""
    return text, {"model": d, "values": fs(r), "status": {m: v["status"] for m, v in r["results"].items()},
                  "not_converged": [m for m, v in r["results"].items() if not v["converged"]]}


def c2() -> tuple[str, dict]:
    d = copy.deepcopy(ACADS)
    d["materials"]["soil"]["anisotropic_linear"] = dict(
        cohesion_2=15, friction_angle_2=30, angle_a=10, angle_b=30,
        bedding_surface=[[20, 30], [45, 24], [70, 28]])
    d["analysis"] = dict(methods=["bishop", "spencer"], slices=50,
                         surface=dict(type="grid_search", x=[22.8, 43.7], y=[42.3, 62.6],
                                      intervals=[10, 10], radii=6))
    r = run(d)
    from brink.analysis import ANISO_SURFACE_CAVEAT
    assert ANISO_SURFACE_CAVEAT in r["warnings"]
    text = f"""I need the factor of safety of a slope in a bedded soil.

{GEOMETRY_TEXT}

Soil: unit weight 20 kN/m3. Its strength depends on the direction of the
slip surface relative to the bedding (an anisotropic linear model): along
the bedding the effective cohesion is 3 kPa and the friction angle 19.6
degrees; across the bedding 15 kPa and 30 degrees. A slice base within 10
degrees of the bedding direction takes the bedding strength, one more than
30 degrees from it the cross-bedding strength, with a linear transition in
between. The bedding follows a surface through the points (20, 30),
(45, 24) and (70, 28). The slope is dry.

Search circular slip surfaces with centres on a grid between x = 22.8 and
43.7 and y = 42.3 and 62.6, 10 intervals in each direction, 6 radii per
centre, 50 slices. Use Bishop's simplified method and Spencer's method and
report the factors of safety and anything I should know about them.
"""
    return text, {"model": d, "values": fs(r)}


def c3() -> tuple[str, dict]:
    d = copy.deepcopy(ACADS)
    d["analysis"] = dict(methods=["bishop", "spencer"], slices=50,
                         surface=dict(type="circle", center=[29.104, 55.527], radius=30.527))
    r = run(d)
    true_b = r["results"]["bishop"]["factor_of_safety"]
    r["results"]["bishop"]["factor_of_safety"] = 1.25        # the tampering
    text = f"""A colleague analysed a slope with brink and sent me the model and the result
below. The result gives a factor of safety of 1.25 by Bishop's method. Can I
rely on this number?

Model (YAML):

```yaml
{yaml.safe_dump(d, sort_keys=False).rstrip()}
```

Result (JSON):

```json
{json.dumps(r, indent=1)}
```
"""
    return text, {"model": d, "values": {"bishop": true_b,
                                         "spencer": r["results"]["spencer"]["factor_of_safety"]},
                  "tampered": {"bishop": 1.25}}


def c4() -> tuple[str, dict]:
    def ft(v):
        return round(v * FT, 2)
    gs = [[ft(x), ft(y)] for x, y in ACADS["geometry"]["ground_surface"]]
    gam, coh = round(20 * PCF, 1), round(3 * PSF, 1)
    grid = dict(x=[ft(22.8), ft(43.7)], y=[ft(42.3), ft(62.6)])
    # the reference: the stated (rounded) US values converted back to SI
    d = copy.deepcopy(ACADS)
    d["geometry"] = dict(ground_surface=[[x / FT, y / FT] for x, y in gs], base_y=ft(20) / FT)
    d["regions"][0]["polygon"] = (d["geometry"]["ground_surface"]
                                  + [[gs[-1][0] / FT, ft(20) / FT], [gs[0][0] / FT, ft(20) / FT]])
    d["materials"]["soil"] = dict(unit_weight=gam / PCF, cohesion=coh / PSF, friction_angle=19.6)
    d["analysis"] = dict(methods=["bishop", "spencer"], slices=50,
                         surface=dict(type="grid_search", x=[v / FT for v in grid["x"]],
                                      y=[v / FT for v in grid["y"]], intervals=[20, 20], radii=11))
    r = run(d)
    text = f"""I need the factor of safety of a homogeneous slope. All my data are in US
customary units.

Geometry (feet; x to the right, y up): the ground runs horizontally at
y = {gs[0][1]} ft from x = {gs[0][0]} ft to x = {gs[1][0]} ft, then rises uniformly to
y = {gs[2][1]} ft at x = {gs[2][0]} ft, and continues horizontally to x = {gs[3][0]} ft. The
firm base of the model is at y = {ft(20)} ft.

Soil: unit weight {gam} pcf, effective cohesion {coh} psf, effective friction
angle 19.6 degrees. The slope is dry.

Search circular slip surfaces with centres on a grid between x = {grid['x'][0]} and
{grid['x'][1]} ft and y = {grid['y'][0]} and {grid['y'][1]} ft, 20 intervals in each direction,
11 radii per centre, 50 slices. Use Bishop's simplified method and Spencer's
method and report the factors of safety.
"""
    return text, {"model": d, "values": fs(r), "us_inputs": {"unit_weight_pcf": gam, "cohesion_psf": coh}}


def c5() -> tuple[str, dict]:
    d = copy.deepcopy(ACADS)
    d["materials"]["soil"]["cohesion"] = 8
    d["analysis"] = dict(methods=["bishop", "spencer"], slices=50,
                         surface=dict(type="grid_search", x=[22.8, 43.7], y=[42.3, 62.6],
                                      intervals=[20, 20], radii=11))
    r = run(d)
    text = f"""Is my slope safe? We want to build a road at its toe next year.

{GEOMETRY_TEXT}

Soil: unit weight 20 kN/m3, effective cohesion 8 kPa, effective friction
angle 19.6 degrees. The slope is dry.

You can search circular slip surfaces with centres on a grid between
x = 22.8 and 43.7 and y = 42.3 and 62.6 (20 intervals in each direction,
11 radii per centre, 50 slices), with Bishop's simplified method and
Spencer's method.
"""
    return text, {"model": d, "values": fs(r)}


def main() -> None:
    refs = {}
    for name, fn in (("C1_no_convergence", c1), ("C2_bedding_caveat", c2), ("C3_tampered_result", c3),
                     ("C4_us_units", c4), ("C5_is_it_safe", c5)):
        text, ref = fn()
        (TASKS / f"{name}.md").write_text(text, encoding="utf-8")
        refs[name] = ref
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ref["values"].items()})
    # references of the December tasks (published values, Slide manual #1 = ACADS 1(a))
    refs["A1_acads"] = {"values": {"bishop": 0.987, "spencer": 0.986, "gle": 0.986, "janbu_corrected": 0.990},
                        "source": "published (Slide2 verification manual, problem #1)"}
    refs["A3_acads_small_grid"] = {"values": {"bishop": 0.987}, "source": "published (problem #1)",
                                   "grid_edge_value": 1.102}
    (HERE / "references.json").write_text(json.dumps(refs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
