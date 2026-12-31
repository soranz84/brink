# brink input format: the short guide

This page is enough for a slope with soil layers, a water table and a search
for the critical circle. Every key shown is spelled exactly as brink expects
it; unknown keys are rejected. Special features: see the topics at the end.

SI units only: m, kPa, kN/m3, degrees. x to the right, y up.

```yaml
brink: "0.6"                     # format version, a string
title: Cut in sand over clay
units: SI
geometry:
  # ground from left to right, x strictly increasing (a vertical face: shift x by 0.01)
  ground_surface: [[0, 5], [20, 5], [29, 11], [60, 11]]
  base_y: 0                      # bottom of the model, e.g. top of rock
materials:                       # a mapping: name -> properties (not a list)
  sand: {unit_weight: 18, cohesion: 1, friction_angle: 34}
  clay: {unit_weight: 19.5, cohesion: 10, friction_angle: 22}
  # optional: unit_weight_saturated (below the water table; default: unit_weight)
  # undrained (total stress): cohesion = su, friction_angle: 0
regions:                         # polygons; together they cover the ground down to base_y
  - material: sand
    polygon: [[26, 9], [60, 9], [60, 11], [29, 11]]
  - material: clay
    polygon: [[0, 0], [60, 0], [60, 9], [26, 9], [20, 5], [0, 5]]
water:                           # leave the whole block out for a dry slope
  water_table: [[0, 5], [20, 5], [60, 8]]    # over the whole model width
  # or, instead of water_table:  ru: 0.2
analysis:
  methods: [bishop, spencer]     # ordinary, bishop, janbu_corrected, spencer, gle
  surface:
    type: grid_search            # trial circles: centres on a grid x radii
    x: [17, 32]                  # [min, max] of the centres
    y: [12.2, 29]                # [min, max] of the centres, above the crest
    # optional, with defaults: intervals: [20, 20], radii: 11
    # refine: true               # refine the critical circle; recommended for design
    # slope_limits: [5, 55]      # both ends of the slip surface within this x range
```

**Search grid, a first choice** for a slope of height H: x from H/2 outside
the toe to H/2 behind the crest, y from 0.2 H to 3 H above the crest. If the
result warns that the critical centre is on the edge of the grid, extend the
grid on that side and run again.

**One given circle** instead of a search:
`surface: {type: circle, center: [22, 17], radius: 12.5}`

**A search for a non-circular surface**, needed for example with a thin weak
layer: `surface: {type: path_search}` with `methods: [spencer, gle]`
(janbu_corrected works too; bishop and ordinary also need a moment point,
`analysis.axis: [x, y]`). See the topic `noncircular`.

**Common mistakes:** `surface` instead of `ground_surface`, `table` instead of
`water_table`, `c` or `phi` instead of `cohesion` or `friction_angle`, a list
of materials instead of a mapping, more than two numbers in `x` or `y`.

Get every input from the user. Do not invent soil data, water levels or
geometry; say which values you assumed.

## Topics

Only for these features, ask for the topic (tool: `brink_schema` with `topic`;
shell: `brink schema TOPIC`). The answer is that part of the JSON Schema.
