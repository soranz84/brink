# Changelog

All notable changes to brink. Versions follow [semantic versioning](https://semver.org/);
before 1.0 the input format and interfaces may still change.

## 0.1.0 — 2026-12-03

First public release. brink is a developing engineering tool under
verification; it does not replace qualified engineering judgement or
independent review.

### Engine
- Two-dimensional limit-equilibrium methods of slices: Ordinary (Fellenius),
  Bishop simplified, Janbu simplified and corrected, Spencer,
  Morgenstern–Price / GLE (half-sine), Corps of Engineers #1 and #2,
  Lowe–Karafiath; every solver returns a status, and a factor of safety only
  when it converged and passed the admissibility checks.
- Circular (grid, Auto Refine, Slope Search) and non-circular (block, path,
  Monte-Carlo optimisation) slip-surface searches; composite surfaces.
- Water tables, piezometric lines, r_u, pore-pressure grids, ponded water,
  tension cracks, seismic coefficient, rapid drawdown (Corps 2-stage,
  Duncan–Wright–Wong, Lowe–Karafiath), power-curve and undrained-profile
  strength, reinforcement (anchors, nails, geotextiles, micro-piles).
- Spencer/GLE results report an interslice strength margin
  (Morgenstern & Price 1965) as a warning when below 1.

### Interface for agents
- Input format 0.2: YAML validated against a JSON Schema
  (`brink/schema/model.schema.json`): SI units, ground polyline,
  Mohr–Coulomb regions, water table or r_u, soil nails, one circle or a
  circular grid search with optional multi-start local refinement, and a
  reliability section (FORM with a search check at the design point and an
  optional Monte Carlo and importance-sampling checks). Format 0.1 models
  are read unchanged.
- Markdown tables of every result (`brink run --tables`, `brink.api.tables`,
  returned by the MCP server with each result).
- Analyses as jobs in the MCP server: `brink_run` returns the result within
  `wait_seconds` or a job id (`brink_job_status`, `brink_job_result`,
  `brink_job_cancel`), sends progress notifications while it waits, and
  computes identical inputs once.
- Command line `brink validate | run | plot | schema | mcp`, the library
  `brink.api`, figures of the model and the result, an MCP server and an
  agent skill (`skills/brink`).

### Verification
- Against the Rocscience Slide2 Slope Stability Verification Manual (primary
  model file per problem; acceptance |d| <= max(0.005, 0.5 % of the
  published value)): 214 of 256 method comparisons in 95 problems pass;
  see `report/overview.pdf` for every comparison and the open items.
- ACADS 1(a) through brink's own input format: within 0.06 % of the
  published values.
