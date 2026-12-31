---
name: brink
description: Run two-dimensional limit-equilibrium slope-stability analyses with brink (factor of safety by Ordinary, Bishop, Janbu corrected, Spencer, GLE; circular slip surfaces by one circle or a grid search, non-circular ones by a given polyline, block search, path search or particle swarm; weak layers; anisotropic strength). Use when the user asks for a slope stability check, a factor of safety of a slope, embankment or cut or wants to set up, validate, run or explain a brink model (YAML). Covers writing the input, reading the JSON result and reporting non-convergence, warnings and unverified features honestly.
---

# brink: slope stability for agents

brink is an open-source limit-equilibrium engine driven from the command line.
You write a YAML model, `brink validate` checks it, `brink run` analyses it and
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

**Checking a result you did not compute in this session** (a colleague's
`result.json`, an earlier session's): `brink verify result.json model.yaml`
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

If the brink MCP server is connected, use its tools instead of the shell:
`brink_validate`, `brink_plot_model` (returns the input figure),
`brink_run` (returns the result JSON and the result figure) and
`brink_schema` (the short guide; with `topic`, one feature). The rules below apply in the same way. A long analysis
(fine grids, refinement, reliability) comes back as `{"status": "running",
"job_id": ...}` after `wait_seconds`: call `brink_job_result` with that id
(and the same model, to get tables and figure) until it is done. Do not work
around a slow analysis by computing on fixed surfaces yourself: that skips
brink's search checks. Do not resubmit an identical model; it is cached.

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
- The grid alone can miss the minimum by several per cent. For design, for
  any comparison against a target and in optimisation, set `refine: true`
  (the result shows the grid value and the refined one in
  `search.refine`); if a design is close to its target, check it once more
  with a finer grid before reporting it.
- A Spencer/GLE result may carry the warning *interslice shear exceeds the
  boundary strength* with a ratio. Close to 1 (e.g. 0.9) is common in
  accepted solutions; well below 1 (e.g. under 0.5) means the solution may
  not be physically admissible: compare with Bishop on the same surface and
  say so.
- A Spencer/GLE result may carry the warning *the line of thrust lies
  outside the sliding mass on all N slice boundaries*. The value is kept,
  but such roots were 7-45% below the published values in brink's
  verification set (non-circular surfaces, steep lambda); some correct
  solutions (infinite slopes) give it too. Do not present that method's
  value as reliable on its own: compare with Bishop and Janbu on the same
  surface and tell the user.
- On a non-circular surface a Spencer result carries `gle_check`: GLE on the
  same surface (or GLE's own minimum, see `compared_with`) and the ratio.
  Below 0.9 it has the warning *Spencer is N% below GLE*: the value is
  probably a false solution. Do not report it as the governing factor, tell
  the user and check with GLE, Janbu and another search seed. A GLE result
  carries `spencer_check` in the same way; its warning *GLE is N% below
  Spencer* says "is probably" (ratio below 0.8) or "may be" a false
  solution (0.8 to 0.9): pass on that wording. No warning is no proof:
  false solutions that Spencer and GLE share are not found, so compare with
  Janbu too. `compared_with: null` means no check was possible.
- A warning that `failure_direction` is opposite to the way the ground
  descends (no part of the ground falls in the stated direction) usually
  means the direction was set wrongly: correct it unless the mass really
  moves uphill (a passive wedge, a mass pushed by a load). On an embankment
  or a cut either face is a valid direction; there is no warning, but
  `auto` picks the steepest face, so state the face the user means.
  The status `driving_below_limit` means a surface with (almost) no
  driving force; if a whole search ends with no admissible surface for this
  reason, check `failure_direction` before anything else.
- The status `leaves_model` (a circle that meets a side of the model below
  the ground surface) or `below_model_base` means the model is too small for
  a circle the user specified, not that the slope is unstable or stable.
  Extend the ground surface and the regions, or lower `base_y`, after asking
  the user what soil is there; do not move the circle to make it fit.
- A model with `anisotropic_linear` and a `bedding_surface` carries the
  warning *anisotropic strength with a bedding surface: ... can differ by
  about 1%*. Pass it on. It means the result depends on where the slices
  are cut next to a bend of the bedding surface; another program can give
  about 1% more or less. Do not treat a margin of that size as decisive.
- Every Spencer/GLE result carries `equilibrium_curves`: the factor of safety
  from moment equilibrium and from force equilibrium as functions of lambda,
  and how often they cross near the solution. A clear solution crosses once.
  The warning *the moment and force equilibrium curves F(lambda) cross N
  times* (or *a curve has no solution near its neighbours*) means the
  solution may be fortuitous: do not present that method's value as reliable,
  show the user the curves (`brink run --lambda-figure curves.png`) and
  compare with the other methods.
- With nails, read `critical_surface.support_forces`: which nails cross the
  surface, their force (kN per m run) and what limits it (`tensile`,
  `plate`, `pullout`). A nail that does not reach beyond the critical surface
  contributes nothing.
- Exit codes: 0 all converged; 1 invalid input; 2 analysed but some method did
  not converge; 3 internal error (report it as a brink failure, with the
  error text and do not present any result).

## Reporting

`brink_run` (MCP) also returns the result as Markdown tables (materials,
methods, nails, reliability, warnings); `brink run --tables out.md` writes them
from the command line, `brink.api.tables(model, result)` from Python. Show these
tables to the user rather than retyping numbers.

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

Soil nails (format 0.2), one entry per row, heads on the ground surface:

```yaml
supports:
  - {type: soil_nail, name: upper, head: [12.5, 11.25], inclination: 15, length: 8,
     spacing: 1.5, tensile_capacity: 349.7, bond_strength: 31.4}   # optional: plate_capacity
```

A nail is passive and pulls along its axis with min(tensile_capacity,
plate_capacity, bond_strength x its length beyond the slip surface) divided by
the spacing. `inclination` is in degrees below the horizontal, pointing into the
slope; capacities are per nail (kN, kN per m). Ask the user whether the
capacities are characteristic or design (factored) values and say which they
are in the report.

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

Reliability (format 0.2): the model's values are the means; list the random
parameters with their coefficients of variation. brink runs FORM on the limit
state F - 1 = 0 of one method on the critical surface found at the means:
a circle or (format 0.6) a non-circular surface (a given polyline, block
search, path search, particle swarm). With a non-circular search the check
at the design point runs the whole search again (same settings and seed), up
to four times: expect several times the run time of the search alone.

```yaml
reliability:
  method: spencer            # must be among analysis.methods
  target_beta: 3.8
  variables:
    - {parameter: cohesion, material: soil, distribution: lognormal, cov: 0.3}
    - {parameter: tan_friction_angle, material: soil, distribution: lognormal, cov: 0.15}
    - {parameter: unit_weight, material: soil, distribution: normal, cov: 0.03}
    - {parameter: ru, distribution: normal, cov: 0.3}
  monte_carlo_samples: 0     # e.g. 2000 for a Monte Carlo check near beta = 0-2
  importance_samples: 0      # e.g. 1000: check of FORM around the design point (beta 3-5)
```

Report `reliability.beta`, `probability_of_failure`, `design_point`, `alpha`,
the `governing_surface` and the reliability `status`. brink searches the
critical surface again at the design point; when another surface fails there it
repeats FORM on that surface (`rounds`, `surface_updates`) and the lowest beta
governs. If `search_check_consistent` is false, beta is only an upper bound and
must not be reported as the reliability of the design. `meets_target` is true
only when beta reaches the target and the check is consistent; never claim a
target is met otherwise. For a design decision at beta around 3-5, add
`importance_samples` (e.g. 1000) and report its beta and 95% interval next to
FORM's; both are computed on the governing surface.

### Probabilistic sampling (format 0.6)

Format 0.6 adds variables as other programs define them, correlations and
sampling with a search of the critical surface for each sample (an "overall
slope" probabilistic analysis):

```yaml
reliability:
  method: bishop
  form: false                # sampling only (default true: FORM as above)
  seed: 1
  variables:
    - {parameter: cohesion, material: soil, distribution: lognormal,
       standard_deviation: 3, minimum: 1, maximum: 19}     # truncated
    - {parameter: friction_angle, material: soil, distribution: normal,
       standard_deviation: 3}                               # phi' in degrees
    - {parameter: unit_weight, material: soil, distribution: uniform,
       minimum: 18, maximum: 20}
  correlations:
    - {variables: [soil.cohesion, soil.friction_angle], coefficient: -0.5}
  sampling: {samples: 1000, scheme: latin_hypercube, surface: search}
```

- `friction_angle` samples phi' itself; `tan_friction_angle` samples tan phi'.
  A material takes one of the two.
- Normal and lognormal take `cov` or `standard_deviation`. With `minimum` and
  `maximum` they are truncated: the distribution is conditioned on the interval;
  the mean and standard deviation are those of the untruncated distribution.
  Slide2's "relative minimum/maximum" r gives minimum = mean − r and
  maximum = mean + r. `uniform` needs `minimum` and `maximum`. The model's
  nominal value must lie inside the bounds.
- Correlations act on the underlying standard normal variables (Nataf without
  adjustment). Say so when the user compares with another program, whose
  method may differ.
- `sampling.surface: search` runs the model's whole search for every sample:
  `samples` times the run time of one analysis. Use a coarse grid with
  `refine: true` (seconds per sample). Tell the user the expected time before
  starting; use brink_job_result to wait.
- Report `reliability.sampling`: `probability_of_failure` with
  `pf_95_interval`, `mean_factor_of_safety`, `sd_factor_of_safety`, `samples`
  and `evaluated`. Pass on `not_evaluated` and `search_warnings`. A few hundred
  samples resolve P_f of about 0.05–0.5. They do not resolve a small P_f: say
  that and use FORM or importance sampling for those.
- Checked against two of Rocscience's Response Surface examples (1 and 5,
  Tutorial 1 slope, Bishop, 1000 samples): P_f and mean F lie within the
  sampling scatter of Slide's 100-sample results (README). The other examples
  have no published model, so other cases (non-circular surfaces, loads, water)
  are not checked against an independent reference.

## Non-circular slip surfaces, weak layers, anisotropic strength (format 0.3)

Instead of a circle or a grid, `analysis.surface` can be:

```yaml
  surface: {type: polyline, points: [[28, 25], [35, 22], [45, 24], [55, 35]]}  # one given surface
  surface: {type: path_search, surfaces: 5000}                                # random paths from the toe
  surface: {type: particle_swarm, vertices: 8, particles: 50, max_iterations: 500}
  surface:
    type: block_search                       # one vertex from each window, line, point
    surfaces: 5000
    objects:
      - {type: window, points: [[30, 21], [38, 21], [38, 24], [30, 24]]}
      - {type: line, points: [[40, 22], [48, 22]]}
      # also {type: point, points: [[x, y]]} and {type: polyline, points: [...]}
    left_projection_angle: [135, 135]        # degrees CCW from +x, up to the ground
    right_projection_angle: [45, 45]
```

Options of every search: `slope_limits` ([a, b] or [[a, b], [c, d]] with
one range per end), `convex_only`, `optimize` (default true),
`max_concave_angle`, `seed`. `max_concave_angle` limits the kinks of the
optimised surfaces: default 5 degrees in format 0.6 (as the commercial
programs; strongly concave surfaces can give spurious Spencer/GLE minima),
`null` for no limit, 0 with `convex_only`; formats 0.3 to 0.5 have no limit.
The result records the limit used (`search.max_concave_angle` and its
`source`): report it. Bishop and Ordinary on a non-circular surface
need a moment point, `analysis.axis: [x, y]`; Spencer, GLE and Janbu corrected
do not (prefer them). The searches rank surfaces by Janbu corrected and solve
Spencer and GLE on the best ones.

```yaml
weak_layers:                   # seams the slip surface follows when it reaches them
  - {name: seam, material: clay_seam, polyline: [[0, 6], [50, 8]]}
analysis:
  weak_layer_handling: automatic   # or snap
materials:
  shale:                       # cohesion/friction_angle: strength ALONG the bedding
    unit_weight: 24
    cohesion: 5
    friction_angle: 18
    anisotropic_linear: {cohesion_2: 40, friction_angle_2: 35, angle_a: 10, angle_b: 30,
                         bedding_angle: 12}    # or bedding_surface: [[x, y], ...]
```

Reporting a non-circular result:
- The search is random. The warning says so: a non-circular minimum is a low
  value found, not a proven minimum. For a design check run again with another
  `seed` (and more `surfaces`) and report the lowest converged value with both
  runs.
- Keep `optimize: true` (the default) for any number that will be used. Without
  it the factor of safety can be 10% or more too high (unconservative). With it
  a run takes minutes to tens of minutes: use the job tools and wait.
- Spencer or GLE may have no root on some surfaces (sharp single-vertex wedges);
  that is reported as `no_root_in_range` / `no_admissible_surface`, not hidden.
- The optimiser can reach zigzag surfaces on which Spencer/GLE have a
  solution that Bishop and Janbu do not share. Such results usually carry the
  equilibrium-curve warning above; look at the surface in the figure and say
  so when it is not a plausible mechanism. `search.scan_rejected` counts
  candidate minima the search discarded because their value depended on the
  solver's trial values.
- `critical_surface.points` is the surface; `weak_layers_on` lists the layers
  it follows. A warning that an end lies on a slope limit means: widen the
  limits and run again.

## Surface loads, Hu, seismic loading and the failure direction (formats 0.3 to 0.6)

```yaml
brink: "0.6"
loads:                           # force per metre of slope width
  - {type: distributed, points: [[23, 27.75], [43, 27.75]], intensity: [20, 20]}   # kPa at each end
  - {type: distributed, points: [[80, 40], [70, 40]], intensity: [20, 40], direction: 270}
  - {type: point, point: [12, 8], magnitude: 13.2}              # kN/m, e.g. a line load (format 0.6)
  - {type: point, point: [30, 15], magnitude: 334, direction: 180}   # horizontal, toward -x
analysis:
  failure_direction: left_to_right   # or right_to_left; default auto (format 0.6)
water:
  water_table: [[0, 8], [50, 14]]
  hu: parallel_seepage           # or a number 0..1; default 1 (hydrostatic)
seismic:
  kh: 0.15                       # pseudo-static, horizontal (format 0.4)
  kv: 0.05                       # vertical, POSITIVE DOWNWARD (format 0.6); optional
```

Both ends of a load lie on the ground surface, on one straight piece of it
(split a load at the ground's vertices). The intensity varies linearly from
the first end to the second; `direction` is the direction the load acts, in
degrees counter-clockwise from +x (270, downwards, is the default). A
distributed load's intensity is per horizontal metre, also on sloping ground:
a pressure p normal to ground inclined at angle a is `intensity` p / cos(a)
with the normal as `direction`. A point load lies on the ground surface (or
on a vertical face); it acts on a slip surface only if it lies over the
sliding mass or on a face above the exit point (a wall): one beyond the
surface's ends is left out. Ask the user whether a load is characteristic or
design (factored) and say which; brink has no partial factors.

`failure_direction` states which way the mass moves (`left_to_right`: toward
+x). Without it brink takes it from the steepest ground segment, downhill;
give it whenever the ground is not one plain slope (a ditch, a step, a level
ground: brink then warns) and for a mass pushed uphill (passive earth
pressure). Every result reports `settings.failure_direction` (the direction
used and whether it came from the model or the geometry).
`hu: parallel_seepage` (format 0.3 called it `auto`) reduces the pore
pressure below a sloping water table to u = gamma_w h cos²(a), a the water
table's inclination; ask before using it (it assumes steady seepage parallel
to the water table).

`seismic.kh` puts a horizontal force kh x W at each slice's centroid, in the
direction of sliding, in every method. Ask the user for kh and where it comes
from (e.g. a design code's formula); report it with the result
(`settings.seismic_kh`). `seismic.kv` adds a vertical force kv x W at the
centroid, positive downward (negative: upward); the horizontal force stays
kh x W. Programs and codes differ in the sign convention of a vertical
coefficient: confirm the direction with the user. If the code asks for
both (e.g. upward and downward), run both and report the lower F.

## Anchors (format 0.6)

```yaml
supports:
  - {type: anchor, name: row 1, head: [20, 12], inclination: 20, length: 8, spacing: 2,
     tensile_capacity: 1000, bond_strength: 200, bond_length: 3,   # kN, kN/m, m from the tip
     application: active}       # or passive (required); force_direction: parallel (default) | tangent | bisector
```

The head lies on the ground surface (or a wall face); the anchor points into
the slope. Without `bond_strength`/`bond_length` it is end-anchored
(min(tensile, plate)). `application` is required and matters: `active`
applies the force to the mass (prestressed anchors), `passive` adds it to the
shear resistance, divided by F. Ask the user which; give design (factored)
capacities if they ask for a design check. Results list the force of every
anchor and nail crossing the critical surface and which capacity governed
(`support_forces`); report them.

## Geotextiles (format 0.6)

```yaml
supports:
  - {type: geotextile, name: layer 1, points: [[8.7, 14.7], [15, 14.7]],   # face end first
     tensile_strength: 10, anchorage: face, connection_strength: 40,       # kN/m; none | face | embedded | both
     interface_friction_angle: 28, adhesion: 0, coverage: 100,             # deg, kPa, %
     application: passive}                                                  # or active (required)
```

The force is the smallest of the tensile strength, the pull-out resistance
beyond the slip surface (none if that end is anchored) and the stripping
resistance inside the mass (plus the connection strength at an anchored face
end), from the interface shear a + sigma_v' tan(delta) on both faces. Ask
the user for the anchorage, the interface properties and active or passive;
never assume them. Results report each layer's force and what governed it.

## Piles (format 0.6)

```yaml
supports:
  - {type: pile, name: row A, points: [[9, 4], [9, -2]], spacing: 1.0,   # top first, m
     failure_mode: shear, shear_capacity: 10.7,                           # kN per pile
     application: passive}                                                 # or active (required)
  # failure_mode: efw        -> equivalent_fluid_unit_weight (kN/m3), top_pressure (kPa), force_location
  # failure_mode: ito_matsui -> diameter (m, < spacing), force_location (intersection | centroid)
```

The force acts along the slip surface at the crossing, against sliding.
Shear is verified against Slide; Ito & Matsui agrees with Slide within about
2% in force (0.4% in F) on one problem; EFW is checked against its formula
only: say so when reporting a result that depends on a pile.

## Tension cracks (format 0.6)

```yaml
tension_crack:
  depth: 2.5                 # m below the ground; or line: [[x, y], ...] = bottom of the crack zone
  water: dry                 # dry | full | pore_pressure | {fraction: 0.5} | {depth: 1.0} | {level: [[x, y], ...]}
  # unit_weight_water: 10    # optional; default water.unit_weight_water, else 9.81
```

A slip surface that reaches the bottom of the crack zone on its upper side
ends there in a vertical crack up to the ground; water in the crack pushes
with gamma_w h^2 / 2 at h/3 above its bottom. `water` is required: ask the
user (a crack full of water can lower F a lot). A surface lying wholly inside the zone gets the status
`inside_crack_zone`. Each critical surface reports `tension_crack` (x,
depth, water force); pass it on.

## Cohesion varying with depth (format 0.6)

```yaml
materials:
  soft_clay:
    unit_weight: 17
    cohesion: 12               # kPa at the top of the layer (or at the datum)
    friction_angle: 0          # undrained: s_u = cohesion + rate x depth
    cohesion_profile: {rate: 1.5}            # kPa per m of depth below the top of the layer
    # cohesion_profile: {rate: 1.5, datum: 10}   # depth below the elevation 10 m instead
```

c = cohesion + rate x depth at each slice base, the depth measured
vertically: below the top of the material's own layer above the base or
below `datum` (above the datum, c = cohesion). A negative rate (c falling
with depth) is allowed as long as c stays >= 0 in the material. Ask the user
where the depth is measured from; the two references differ wherever the top
of the layer is not level. Not with `anisotropic_linear`, weak layers, an
undrained rapid-drawdown material or a random cohesion in `reliability`.

## Sarma's method, non-vertical slices (format 0.6)

```yaml
analysis:
  methods: [sarma]                 # may be listed with spencer etc. on the same surface
  surface: {type: polyline, points: [[14, 2], [24, 3.5], [40, 10]]}   # ends on the ground
  sarma:
    boundary_angles: bisector      # vertical; or per interior vertex an angle (deg from +x) or null
    optimize_angles: false         # true: search the angles giving the lowest F (given numbers stay fixed)
    interslice_strength: average   # {cohesion: 10, friction_angle: 30}; or [[c, phi], ...] per point
```

The mass is cut into wedges by straight boundaries from each interior
vertex up to the ground; bases and boundaries are all at limiting
equilibrium with the same F (force equilibrium only). Only on a given
polyline (no search), dry or with a water table (Hu = 1, ponded water
included); not with loads, seismic, tension cracks, supports, weak layers,
r_u or seepage. Each result has `sarma_wedges` (boundaries, wedge weights,
forces, the critical acceleration at F = 1). A warning about a negative
normal or a tensile interslice force means the wedge system is not
admissible: say so and try other angles or `optimize_angles`. Optimised
angles come from a local search. On Slide2's Sarma problems #1 to #7 the
format gives Slide's F within 0.09%.

## Rapid drawdown (format 0.6)

```yaml
water:
  water_table: [[0, 18], [60, 18]]          # BEFORE drawdown (reservoir level)
rapid_drawdown:
  method: duncan_wright_wong                # army_corps_2stage | duncan_wright_wong | lowe_karafiath | b_bar
  water_table_after: [[0, 11], [60, 14]]    # after drawdown, over the whole model width
  undrained_materials:                      # materials that do not drain; others keep c', phi'
    core: {cohesion_r: 8, friction_angle_r: 16}   # total-stress (R) envelope, kPa and deg
    # with b_bar: core: {b_bar: 1.0}
```

Each circle is analysed in stages for each method: before drawdown
(effective stresses, gives each base its consolidation stresses), after
drawdown (an undrained material gets s_u from them, with phi = 0) and for
`duncan_wright_wong` a third stage where a base takes its drained strength
if that is lower. `b_bar` is one effective-stress analysis with the pore
pressure of the undrained materials reduced by b_bar x the removed water.
Saturated unit weights follow the water table before drawdown. Only
circles (`circle`, `grid_search`) and Bishop, Spencer and GLE; not with
distributed loads, tension cracks, supports, seismic or reliability. Ask the
user for the method, the two water levels, which materials are undrained and
their R envelope (from consolidated-undrained tests); never assume them.
Each result has `rapid_drawdown_stages` (F of each stage, slices drained in
stage 3); report the final F and say it is the after-drawdown value. The
format reproduces the engine's results on Slide2's drawdown problems #95 to
#101 (Bishop within 0.1% of the published values).

## Finite-element seepage (format 0.5)

Pore pressures from a steady seepage calculation instead of a drawn water
table: give every material its hydraulic conductivity and say where water
enters and leaves. Needs the rift package (`pip install
git+https://github.com/soranz84/rift`); without it brink refuses the model and
says so.

```yaml
brink: "0.5"
materials:
  fill: {unit_weight: 19, unit_weight_saturated: 20, cohesion: 5, friction_angle: 30,
         hydraulic: {ks: 1.0e-6}}                  # m/s, saturated
  found: {unit_weight: 20, cohesion: 10, friction_angle: 28,
          hydraulic: {ks: 1.0e-7, model: van_genuchten, alpha: 0.5, n: 1.6}}
water:
  seepage:
    boundaries:
      - {where: left, total_head: 18}                       # reservoir level against the left side
      - {where: ground, x: [0, 15], total_head: 18}         # the submerged part of the ground
      - {where: ground, x: [20, 60], seepage_face: true}    # water may leave here
      # - {where: ground, x: [30, 60], infiltration: 1.0e-8}  # rain, m/s, into the ground
      # - {where: right, y: [0, 4], total_head: 4}          # part of a side: y range
    mesh: {columns: 80, rows: 20}                            # default
```

- `where` is `left`, `right` (the sides), `ground` or `base`; narrow it with
  `x` (ground, base) or `y` (sides). Exactly one of `total_head`,
  `seepage_face` or `infiltration` per entry. Every boundary not named is
  no-flow. At least one fixed head or seepage face is needed.
- Conductivity models: `constant` (default), `van_genuchten` (`alpha` 1/m,
  `n` > 1, optional `m`), `gardner` (`a`, `n`), `table` (`table: [[pressure
  head <= 0, k], ...]`). Only the ratios of conductivities matter for the pore
  pressures, but infiltration must be in the same units as `ks`.
- Ask the user for the conductivities and the boundary heads; never invent
  them. A reservoir level is a `total_head` on the side and on the submerged
  ground; a downstream face that may seep is a `seepage_face`.
- The mesh follows the ground in columns from `base_y`; each element takes
  the material at its centre, so a material boundary inside the model is a
  staircase. brink solves the same problem again on a mesh of half the
  element size and states in a warning how much the pore pressure changes:
  pass that warning on and refine `mesh` if the change matters. Suction is
  not used for strength (u = 0 above the water). A water table derived
  from the solution sets the saturated unit weight and ponded water.
- Checked so far on two problems of the Slide2 Groundwater Verification
  Manual (#002 and #007) re-encoded in this format (pore pressures) and one
  factor-of-safety comparison with Slide2 (#007 with strength added: within
  0.3%). That is a first check, not a verification of seepage cases in
  general: say so when reporting.

### Transient seepage (format 0.6)

Pore pressures at a given time after the boundary conditions change, for
example some days after a reservoir rises. The initial state is the steady
solution with `water.seepage.boundaries`; the stages follow one after the
other; the stability analysis uses the pore pressures at the end of the
last stage. Every material of a region needs a `water_content` (its storage).

```yaml
brink: "0.6"
materials:
  fill:
    # ... strength as usual
    hydraulic:
      ks: 1.0e-5                                   # m/s
      model: van_genuchten
      alpha: 1.0
      n: 2.0
      water_content: {model: van_genuchten, theta_s: 0.35, theta_r: 0.05,
                      alpha: 1.0, n: 2.0, mv: 1.0e-4}   # mv: 1/kPa, below the water table
  found:
    hydraulic: {ks: 1.0e-7, water_content: {model: mv, mv: 5.0e-5}}
water:
  seepage:
    boundaries:                                    # initial (steady) state
      - {where: left, total_head: 12}
      - {where: ground, x: [20, 60], seepage_face: true}
    transient:
      stages:
        - duration: 864000                         # seconds (10 days)
          steps: 20                                # equal time steps
          boundaries:                              # the complete set during this stage
            - {where: left, total_head: 18}
            - {where: ground, x: [20, 60], seepage_face: true}
```

- `water_content` models: `mv` (saturated compressibility only, 1/kPa),
  `van_genuchten` (`theta_s`, `theta_r`, `alpha`, `n`, optional `m` and `mv`
  for the saturated part) or `table` (`[[pressure head m, theta], ...]`).
  With `mv` alone the soil above the water table stores almost no water, so
  the water table moves almost at once: use `van_genuchten` or `table` where
  the water table rises or falls through a soil.
- A stage's `boundaries` replace the earlier ones (they are not increments);
  a stage without `boundaries` keeps those of the stage before. Durations
  are in seconds because the conductivity is in m/s. Unlike steady seepage,
  the absolute conductivities and storage matter here.
- To get the factor of safety at several times, run one model per time
  (stages ending at each time).
- brink repeats the analysis on a mesh of half the element size with twice
  the time steps and reports the change of pore pressure: pass it on;
  refine `mesh` or `steps` if it matters.
- rift's transient solver is checked against analytical solutions (Terzaghi,
  Ferris, erfc) and Slide2's transient Groundwater Verification models on
  Slide's meshes (8 of 10 files within tolerance). On brink's terrain mesh it is
  checked only against those limits (unchanged boundaries keep the steady
  state; a long stage reaches the new steady state). There is no
  factor-of-safety benchmark for transient pore pressures yet: say so when reporting.

## Not available in format 0.6

Partial factors, tension cracks defined by a base angle, rapid drawdown on
non-circular surfaces or with
the Ordinary, Janbu or force-equilibrium (Corps of Engineers, Lowe-Karafiath)
methods, non-linear strength,
transient seepage with time functions on the boundaries, Sarma with vertical slices or in a search, reliability
with Sarma.
The engine has some of these, but the input format does not expose them yet.
If the user needs one, say that brink cannot model it yet; do not approximate
it silently (e.g. replacing a load by extra soil weight) unless the user agrees
and the approximation is stated in the answer.

## Installing

From a clone of the repository: `pip install -e .` provides the `brink`
command (or use `python -m brink`). Copy this folder (`skills/brink`) to
`~/.claude/skills/brink` (personal) or `.claude/skills/brink` in a project.
