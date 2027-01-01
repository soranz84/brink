# Non-circular slip surfaces, weak layers, anisotropic strength

Format 0.3 and later. Keys: `brink schema noncircular`, `weak_layers`, `materials`.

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
