# Checks before you report a number

Every check in full. `SKILL.md` has the short list; read this page when a result
carries a warning, a method has no factor of safety or a value looks odd.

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
