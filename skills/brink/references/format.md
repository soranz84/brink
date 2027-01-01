# Input format, command line, Python

The short guide (`brink schema basic`) is enough for most models. This page adds a
larger example, the rules the validator enforces and the details of the commands.

## Input format 0.6 (SI units: m, kPa, kN/m3, degrees; y up)

```yaml
brink: "0.6"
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
water:                         # optional; exactly one of water_table, ru or seepage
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
    refine: true               # local refinement after the grid (recommended for design)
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

## Commands

`brink schema basic` prints a short guide with a complete model and the list of
topics; `brink schema TOPIC` (e.g. `supports`) prints the keys of one feature.
`brink schema` alone prints the full JSON Schema, too long for most agents.
`MODEL` may be `-` to read the model (YAML or JSON) from stdin.

From Python (same answers, as dicts; invalid input gives
`{"status": "invalid_input", "issues": [...]}` instead of an exception):

```python
import brink.api as b
b.validate(model); result = b.run(model); b.plot(model, result, "result.png")
```

`model` may be a dict, YAML text or a file path.

## Checking a result again

For a result you did not compute in this session (a colleague's
`result.json`, an earlier session's) use `brink verify result.json model.yaml`
(MCP: `brink_verify`; Python: `b.verify(result, model)`). It checks that
the model is the result's input (SHA-256), solves every method again on the
recorded critical surface and runs the whole analysis again
(`--surfaces-only` skips the re-run of the search). Report the status:
`reproduced` means this installation of brink computes the same numbers from
that input; it does not mean the numbers are right or the slope is safe.
On `not_reproduced` say which entries differ and do not use the recorded
values; on `input_mismatch` the model is not the one the result came from.
A warning about another brink version means differences may come from
changes between versions.
