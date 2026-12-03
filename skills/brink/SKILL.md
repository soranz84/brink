---
name: brink
description: Run two-dimensional limit-equilibrium slope-stability analyses with brink (factor of safety by Ordinary, Bishop, Janbu corrected, Spencer, GLE; circular slip surfaces; one circle or a grid search). Use when the user asks for a slope stability check, a factor of safety of a slope, embankment or cut, or wants to set up, validate, run or explain a brink model (YAML). Covers writing the input, reading the JSON result, and reporting non-convergence, warnings and unverified features honestly.
---

# brink: slope stability for agents

brink is an open-source limit-equilibrium engine driven from the command line.
You write a YAML model, `brink validate` checks it, `brink run` analyses it, and
both answer in JSON. You then explain the result to the user.

brink is a developing engineering tool under verification. It does not replace
qualified engineering judgement or independent review. Say this whenever you
give a factor of safety that may be used for a decision.

## Workflow

1. **Collect the inputs from the user.** Never invent soil data or geometry.
   If a value is missing (unit weight, cohesion, friction angle, water level,
   geometry), ask. If the user wants an assumption, state it in your answer.
2. **Write the model** (format below), starting from `brink/examples/acads_1a.yaml`.
3. **Validate:** `brink validate model.yaml`. On `"status": "invalid_input"`
   fix every listed issue (`path` says where, `hint` how) and validate again.
   Do not run an invalid model; do not weaken the input to pass validation.
4. **Show the input:** `brink plot model.yaml -o model.png` and show the
   figure to the user, so they can confirm the geometry, materials and water
   before the analysis. A wrong layer boundary is easier to see than to read.
5. **Run:** `brink run model.yaml -o result.json --figure result.png`, then
   read `result.json`.
6. **Check before reporting** (next section), then report with the figure.

`brink schema` prints the full JSON Schema with a description of every key.
`MODEL` may be `-` to read the model (YAML or JSON) from stdin.

From Python (same answers, as dicts; invalid input gives
`{"status": "invalid_input", "issues": [...]}` instead of an exception):

```python
import brink.api as b
b.validate(model); result = b.run(model); b.plot(model, result, "result.png")
```

`model` may be a dict, YAML text or a file path.

If the brink MCP server is connected, use its tools instead of the shell:
`brink_validate`, `brink_plot_model` (returns the input figure),
`brink_run` (returns the result JSON and the result figure) and
`brink_schema`. The rules below apply in the same way.

## Checks before you report a number

- `status` is `"ok"` only if every requested method converged. For each method,
  report a factor of safety **only if** `converged` is `true`. If
  `factor_of_safety` is `null`, give the `status` and `message` instead, in
  plain words; never substitute a number from another method or a guess.
- Read `warnings` and pass every one on. In particular: *critical centre on the
  edge of the search grid* means the true minimum may lie outside the grid;
  extend the grid in that direction and run again before reporting.
- Compare the methods. Bishop, Spencer and GLE usually agree within a few
  per cent on circles. Ordinary is often lower; Janbu corrected can differ.
  A large spread is worth mentioning and investigating, not hiding.
- Look at the critical surface (`critical_surface`: centre, radius, x_left,
  x_right). A tiny surface at the toe or a surface reaching the model edge
  may not be the mechanism the user cares about; say so.
- Exit codes: 0 all converged; 1 invalid input; 2 analysed but some method did
  not converge; 3 internal error (report it as a brink failure, with the
  error text, and do not present any result).

## Reporting

Give, at minimum:
- each method's factor of safety (3 decimals) or why there is none;
- the critical surface (centre, radius, where it meets the ground);
- the search used (grid ranges, intervals, radii, number of surfaces analysed)
  and the number of slices;
- every warning;
- the input hash (`input.sha256`) and `brink_version`, so the result can be
  reproduced;
- the disclaimer above.

Do not call a result "verified", "safe" or "compliant". A factor of safety
above a target value is the user's or their engineer's judgement against
their code or standard, not brink's. Do not describe a feature as verified
unless the user's question is about a case listed as verified in the
repository's `report/overview.pdf`.

## Input format 0.1 (SI units: m, kPa, kN/m3, degrees; y up)

```yaml
brink: "0.1"
title: Cut slope, section A
units: SI
geometry:
  ground_surface: [[0, 10], [10, 10], [30, 20], [50, 20]]   # left to right, x strictly increasing
  base_y: 0                                                 # bottom of the model
materials:
  clay: {unit_weight: 19, cohesion: 8, friction_angle: 24}
  sand: {unit_weight: 18, unit_weight_saturated: 20, cohesion: 0, friction_angle: 33}
regions:                       # polygons; the first region containing a point wins
  - material: sand
    polygon: [[0, 10], [10, 10], [30, 20], [50, 20], [50, 12], [0, 6]]
  - material: clay
    polygon: [[0, 6], [50, 12], [50, 0], [0, 0]]
water:                         # optional; exactly one of water_table or ru
  water_table: [[0, 8], [50, 14]]
analysis:
  methods: [bishop, spencer, gle]   # also: ordinary, janbu_corrected
  slices: 50
  surface:
    type: grid_search          # or: {type: circle, center: [x, y], radius: r}
    x: [10, 40]                # centre grid, above the slope
    y: [25, 50]
    intervals: [20, 20]
    radii: 11
    # slope_limits: [5, 45]    # both ends of a slip surface within this x range
```

Rules the validator enforces, so you can get them right the first time:
- The regions must cover everything between the ground surface and `base_y`.
- A vertical face is two ground points whose x differ by a small amount
  (e.g. `[6, 6]`, `[6.000001, 15]`).
- The water table must span the whole model width. Where it is above the
  ground, the water is ponded and its weight acts on the slope.
- Put the centre grid above and in front of the slope face, wide enough that
  the critical centre is not on its edge.

What `gle` means: the general limit-equilibrium (Morgenstern-Price) method with
a half-sine interslice force function. `spencer` uses a constant function.

## Not available in format 0.1

Non-circular slip surfaces, external loads, reinforcement (anchors, nails,
geotextiles, piles), tension cracks, seismic loading, rapid drawdown,
anisotropic or non-linear strength, finite-element seepage, probabilistic
analysis. The engine has some of these, but the input format does not expose
them yet. If the user needs one, say that brink cannot model it yet; do not
approximate it silently (e.g. replacing a load by extra soil weight) unless
the user agrees and the approximation is stated in the answer.

## Installing

From a clone of the repository: `pip install -e .` provides the `brink`
command (or use `python -m brink`). Copy this folder (`skills/brink`) to
`~/.claude/skills/brink` (personal) or `.claude/skills/brink` in a project.
