# Changelog

All notable changes to brink. Versions follow [semantic versioning](https://semver.org/);
before 1.0 the input format and interfaces may still change.

## Unreleased

### Faster
- Spencer and GLE need about half the time per surface on non-circular surfaces.
  Before brink searches for a jump of the solution to another branch it now
  follows the solution from one scan point to the next, which shows in most
  cases that there is none.
- Slicing is 1.7 to 2.3 times faster: column weights and the distribution of the
  slices are compiled.
- Checked on 37,520 Spencer and GLE solves from 274 verification models: 37,511
  are bitwise the same. Three factors of safety differ by less than 1e-12
  (relative). Six solves without a result now report `no_root_in_range` instead
  of `not_converged`: the former search had taken a second solution for a jump.
  Complete searches on 187 models give the same results as before.

## 0.4.4 — 2027-01-01

### Website
- <https://soranz84.github.io/brink/>: a slope to try, four finished analyses,
  the verification results and the documentation.

### HTML report
- `brink run model.yaml --report report.html` (Python `brink.api.report`, MCP
  `brink_report`): the analysis as one file for the browser that works offline.
  Cross-section to zoom, slices with their values, all warnings, equilibrium
  curves, tables and settings. It contains the model and the result, so the
  reader can check them with `brink verify`.

## 0.4.3 — 2027-01-01

### Claude Code plugin, shorter skill, llms.txt
- `claude plugin install brink --marketplace soranz84/brink` adds the MCP server
  and the agent skill in one step.
- The skill is a core page of about 1,300 words instead of 5,700, with eight
  reference pages in `skills/brink/references` read only when needed. Their text
  is unchanged. The MCP server offers them as `brink://skill/<page>`. If you
  copied the skill by hand, copy the whole folder again.
- New rule for agents, in the skill and in the MCP instructions: never state a
  factor of safety brink did not compute, not even a hand estimate. In two
  test sessions without the tools the agent had given one.
- `llms.txt`: what brink does and how an agent starts it.

### New result figure
- The lowest converged factor of safety and the range of the methods are the
  headline; without a converged method it says so and gives no number.
- The figure shows the slope and the critical surfaces closely. A small map shows
  the whole model with the search grid and the critical centres.
- The sliding mass is shaded, the lowest surface labelled and the warnings are
  written on the figure (up to four, the rest counted). The result has them in full.
- The figure and the tables now include the warnings of each method, for example
  on interslice shear. The tables only counted them before.

### New README
- The README starts with a recorded session, the two install commands and the
  verification result. The details moved to `docs/usage.md`, `docs/methods.md`,
  `docs/verification.md` and `docs/development.md`.

## 0.4.2 — 2027-01-01

### numba is part of the normal installation
- `uvx brink-slope` and `pip install brink-slope` now include numba on Windows
  and Linux (x86-64), Linux on ARM and Macs with Apple silicon, for Python 3.10
  to 3.15. Before, the default installation ran without compiled kernels: a
  slope analysed with a circular and a non-circular search was not finished
  after 280 s, against 102 s on the first run with numba (which compiles) and
  52 s on the second. The calculations are unchanged.
- On other systems (Intel Macs, Windows on ARM) brink still installs without
  numba; the extra `fast` asks for it there.
- The first download is larger: about 78 s instead of 62 s until the MCP server
  answers (two runs each, empty cache). Both are longer than the 30 s some
  clients wait, so the README now runs `uvx brink-slope --version` once first.

### Short description of the input format for agents
- The MCP tool `brink_schema` returns a short guide (4 KB) with a complete
  model instead of the whole JSON Schema (70 KB), which Claude Code cut off.
  With `topic` it returns one feature, cut from the schema (at most 9 KB);
  `topic: full` gives the whole schema. Clients that read the tool's answer as
  JSON need `full`.
- Command line: `brink schema basic` and `brink schema TOPIC`; `brink schema`
  is unchanged. Python: `brink.api.format_guide(topic)`.
- The message for an unknown key names the allowed keys.
- Nine fresh Claude sessions on two tasks: no rejected draft. Five sessions with
  the old description: 3 to 8 rejected drafts each.

## 0.4.1 — 2026-12-31

### Faster start
- `import brink` loads the engine (numba, SciPy) on first use. The MCP server
  answers its first message sooner, about 3.4 s instead of 6.0 s on the
  development computer (five starts each) and `brink --version` no longer loads the engine. Before,
  an agent client could give up on the server. The calculations are unchanged.

## 0.4.0 — 2026-12-31

### Installation from PyPI and the MCP registry
- Prepared for PyPI as `brink-slope` and for the official MCP registry as
  `io.github.soranz84/brink` (`server.json`, `.github/workflows/publish.yml`).
  Agents start it with `uvx brink-slope mcp`.
- matplotlib and mcp are now installed with brink; the extras `plot` and `mcp`
  remain but are empty. numba stays optional (`fast`).
- Fixed: an installed brink did not contain the agent skill, so the resource
  `brink://skill` returned only the short server instructions.
- Fixed: an analysis started through the MCP server hung, on Windows until the
  client sent another message. The worker process had inherited the server's
  input channel (Windows) or a copy of the running server (Linux).

### Two Spencer/GLE solutions on a non-circular surface
- Without supports and horizontal point loads: when a solution has more than
  10% tension between the slices, brink also searches higher and takes the solution with the least
  tension. If more than 10% tension and lambda above 0.15 remain, the surface
  has no solution (status `interslice_tension_reversed_shear`). The limits
  are brink's own choice (`lem.MP_SECOND_TENSION`, `lem.MP_FALSE_SIGNATURE`).
- 98 Slide models searched again. #72 case 2a Spencer 0.855 → 1.401 (published
  1.382), case 2b 0.890 → 1.623 (1.632). #78 case 3b Spencer 0.457 → 0.857
  (0.829), GLE 0.548 → 0.820 (0.837). #78 cases 1b and 2b are now 7% to 9% too
  high, probably because of Slide's tolerance. Small changes in #15, #62 dry
  and #83 profile II. 229 of 273 comparisons pass as before.
- The Spencer warning below is now given for no Slide model and the GLE
  warning only for #85 passive.
- On a surface with a steep, blocked toe neither solution may be good:
  compare with the other methods.

### Concave angles in the search of non-circular surfaces (Slide models)
- A ticked Maximum Concave Angle now limits the optimised surfaces whether or
  not Convex Surfaces Only is ticked. With neither ticked the limit is 2
  degrees (`pathsearch.UNTICKED_CONCAVE_LIMIT`; brink's own choice, based on
  one solved file, not a documented Slide rule).
- With such a limit brink optimises a second time without it, takes the lower
  convex hull of the surface found and optimises that with the limit; the
  lower value is kept (`SearchSettings.convex_restart`). It is off by default
  and not used for models with Convex Surfaces Only or for brink's own format.
- 34 Slide models searched again. Now within the acceptance rule: #15 Spencer
  0.342 → 0.412 (published 0.414), #62 dry Spencer 0.619 → 1.000 (0.999), #79
  deep GLE, #82 Bishop and #86 high Bishop. #83 profile II GLE 0.672 → 1.188
  (1.195) is close. No longer within it: #109 Spencer 1.807 → 1.709 (1.803),
  #77 with water table Spencer 1.567 → 1.553 (1.570) and #15 Janbu 0.417 →
  0.411 (0.418). Only #109 is in the ledger: 229 of 273 comparisons pass
  (before 230); 101 problems pass as before.
- With the new surfaces the Spencer warning below is given for four models
  (no longer #15 and #62 dry) and the GLE warning for three (no longer #83
  profile II).
- #85 active stays 29% to 31% below the published Spencer and GLE values.

### Fixed: "SVD did not converge" stopped a search
- The BOBYQA optimiser now uses its linear model for the step when LAPACK
  cannot invert the matrix (#84 cz-0).

### Warning for a GLE value far below Spencer on a non-circular surface
- The counterpart of the Spencer warning below: a converged GLE result on a
  non-circular surface carries `spencer_check` and has a warning below 0.9
  of Spencer (`convergence.GLE_SPENCER_MIN`). Below 0.8 it says that the
  value is probably a false solution, between 0.8 and 0.9 that it may be
  one. Both limits are brink's own choice. No factor of safety changes.
- On 108 Slide models the warning is given for four: #78 2b and 3b and #83
  profile II, 32% to 44% below the published GLE values, and #85 passive,
  only 3.1% below. `results/gle_spencer_check.json`.

### Warning for a Spencer value far below GLE on a non-circular surface
- A converged Spencer result on a non-circular surface (searched or given)
  now carries `gle_check`: GLE on the same surface and the ratio of the two.
  If GLE has no solution there, GLE's own minimum of the search is used.
  Below 0.9 (`convergence.SPENCER_GLE_MIN`, brink's own choice) the result
  has a warning that the Spencer value is probably a false solution. No
  factor of safety changes. GLE is solved for this check even when only
  Spencer was requested.
- On 107 Slide models the warning is given for six (#15, #62 dry, #72 2a and
  2b, #78 1b and 3b); their Spencer values are 9% to 49% below the published
  ones. It does not find false solutions that Spencer and GLE share (#78 2b,
  #85 active). `verification/spencer_gle_check.py`,
  `results/spencer_gle_check.json`.

### Spencer and GLE on circles: strength floor and denominator limit
- **Strength floor.** On circular surfaces a slice whose strength
  c·l + N′ tan φ would be negative now carries no base shear in Spencer and
  GLE, as already in Bishop, Janbu and Ordinary
  (`lem.MP_STRENGTH_FLOOR = "circles"`). The floor only corrects the root
  found without it (lambda may change by at most 0.05); it never adds a root
  and otherwise the root stays as it was, with its tension warning.
- **Denominator limit.** On circular surfaces a root with D < 0.2 is also
  accepted when m_α itself is at least 0.2 on every slice, at the root and at
  the Janbu simplified F, and min D ≥ 0.5 min m_α (`lem.MP_D_RATIO`; the 0.5
  is brink's own choice, not a published limit).
- All 166 Slide files with a circular critical surface rerun: three factors
  change by more than 0.005%, all towards the published value. #12 Spencer
  1.0937 → 1.0766 (published 1.079) and GLE 1.0712 → 1.0745 (1.077), both now
  pass; #11 Spencer 1.0673 → 1.0642 (1.065). 230 of 273 comparisons pass
  (before 228); README chart redrawn. Non-circular surfaces keep the former
  rules.
- The thrust line and the equilibrium curves use the equations (with or
  without the floor) of the solution they belong to.
- The stored per-file results of #51, #59 and #99_2 were still those from
  before 26 December (batch.json was right) and are now up to date.

### Fixed: a specified circle that leaves the model gave a factor of safety
- A circle given in the input (`surface.type: circle`) that runs into a side
  of the model below the ground surface was analysed on the sliding mass cut
  off by that side, without a warning: on an embankment Bishop 0.675 against
  1.464 with the model extended. One that goes below `base_y` was analysed
  as if the soil went on below the base. Both now give no factor of safety
  but the status `leaves_model` or `below_model_base` and what to extend;
  a reliability analysis on such a circle fails too. A tension crack may
  still end the circle before it reaches the side.
- Not affected: the searches (they already dropped such circles),
  non-circular surfaces (already refused) and the Slide batch (none of its
  43 specified circles is cut off by a side; the five below the base are
  Slide's composite surfaces). The model shared by three test files had
  such a circle and was widened by 10 m. **Results of earlier versions on a specified
  circle near the edge of a model should be run again.**

### No false "uphill" warning on embankments and cuts
- The warning that `analysis.failure_direction` makes the mass move uphill
  is now given only when no segment of the ground descends in the stated
  direction. Before, it fired whenever the stated direction differed from
  the steepest segment, e.g. for the gentler face of an embankment
  (Chowdhury & Xu's example 5). Results are unchanged.

### Strength floor for the force-equilibrium methods
- Corps of Engineers #1/#2 and Lowe–Karafiath now floor the base shear
  strength at zero, τ = max(0, c′ + σ′ tan φ′), as Bishop, Janbu and
  Ordinary already did (`lem.FORCE_STRENGTH_FLOOR`; OGR-Slip2D reports the
  rule from Slide's result files). #51: Corps #2 1.4244 vs Slide 1.422
  (before 1.3988, −1.6%), Lowe–Karafiath 1.2897 vs 1.288. Of the other 28
  Slide files with force methods only #59 Lowe–Karafiath (+0.3%, no
  published value) and #99_2 (+0.03%) change. Spencer and GLE stay without
  the floor (competing λ roots, see the report). Batch entries of #51, #59
  and #99_2 rerun: 228 of 273 comparisons pass (before 227; #51 Corps #2,
  issue #7); README chart redrawn.

### Probabilistic results against the literature
- `verification/probabilistic_literature.py`: Chowdhury & Xu (1995)
  examples 1 and 5 (two surfaces each) and the Li & Lumb slope (Hassan &
  Wolff 1999), with the reference values collected by the cslope project
  (MIT). 10000 Latin hypercube samples on fixed surfaces, Bishop; P_f with
  normal F as in the paper (tolerance ±0.02) and β by the Taylor series
  (±0.03). Examples 1b, 5a, 5b and Li & Lumb (β 2.330 vs 2.336) pass.
  Example 1a fails: 24.3% vs 26.6%; its geometry is a reconstruction and P_f
  moves about two points per 1% in F. Table
  `report/tables/probabilistic_literature.tex`.
- Reference values checked against the paper (28 Dec): it prints F for all
  four circles (1a 1.1178, 1b 1.1088, 5a 1.1625, 5b 1.1479) and P_f to five
  digits; verdicts unchanged. 1a: brink's F is 1.3% higher (cSlope's layer
  thicknesses differ from the paper's Fig. 1) while the spread agrees
  (coefficient of variation 0.169 both). 5b passes by compensation (F +2.7%,
  coefficient of variation 0.185 vs 0.151); not explained. Checked further
  on 28 Dec: first-order and sampled spread agree (0.218), so the paper's
  linearisation is not the cause; no circle on the left face tangent to the
  clay base has the paper's F or spread.
- Example 1 rebuilt from Ireland (1954), the original Congress Street cut
  paper (slope profile, strata and unit weights of its Fig. 1 and Fig. 4).
  For phi = 0, F is linear in the cohesions, so the paper's examples 1-3 fix
  the per-layer coefficients of its circles; on Ireland's geometry circles
  with those coefficients reproduce the paper's F of all three examples
  within 0.25% (clay 2) and 0.56% (clay 3); brink's own lowest circle
  tangent to clay 3 is within 1.1%. Sampling on those circles: 1a P_f 26.5%
  vs 26.6% (before 24.3%, fail), 1b 27.9% vs 27.4%; all cases now pass.

### Input format 0.6: probabilistic sampling, Response Surface verification (issue #12)
- Random variables: `friction_angle` (φ′ in degrees, besides tan φ′),
  `standard_deviation` (instead of `cov`), `uniform` distributions and
  truncation of normal and lognormal ones to `[minimum, maximum]` (the parent
  distribution conditioned on the interval). Variables given with `cov` keep
  the transforms of format 0.2 exactly.
- `reliability.correlations`: coefficients between the underlying standard
  normal variables (Nataf without adjustment); validated for consistency.
- `reliability.sampling: {samples, scheme: latin_hypercube | random, surface:
  search | fixed}`: the factor of safety of each sample, on the critical
  surface searched again for that sample ("overall slope") or on the critical
  surface at the nominal values. Reported: P_f with its Wilson 95% interval,
  mean and standard deviation of F, every sampled F, the samples without a
  converged result and the search warnings counted per message.
  `reliability.form: false` runs the sampling alone.
- `verification/response_surface.py`: Rocscience's Stochastic Response
  Surface Verification Examples 1 and 5 (Tutorial 1 slope); Examples 2, 3, 4
  and 6 are not comparable (no model published). Table
  `report/tables/response_surface.tex`. With 1000 Latin hypercube samples and
  Bishop all three cases pass (P_f inside the 95% interval of Slide's 100
  samples, mean F within two standard errors): Example 1 P_f 9.4% (Slide
  9.0%), Example 5 22.8% (25.0%) uncorrelated and 19.6% (21.0%) with
  ρ = −0.5.

### Groundwater #021: Slide's logged time steps, #021_1 compared
- The #021 decks give 0 time steps: rift now takes Slide's own step times
  from the solver log in the model archive (.low; a short first step, then
  thirds of the stage). #021_2: 0.45% at worst (before 2.2% with an assumed
  fixed step).
- #021_1 is no longer skipped: its stage 1 is not solved (analysis "none"),
  so the initial heads are the deck's pore pressures; its boundary time
  function (not defined in the file) is taken as constant because Slide's
  heads at those nodes stay at the deck's value (checked, the file is
  refused otherwise). 0.43% at worst.
- Groundwater: 22 of 28 comparable files pass (before 20 of 27); transient
  8 of 10. Question 49 updated. rift: `slide_io.step_times`,
  `initial_pore_pressures`, `stage1_analysis`; README section on steady and
  transient seepage.

### Input format 0.6: transient seepage
- `water.seepage.transient: {stages: [{duration (s), steps, boundaries?}]}`:
  pore pressures from staged transient seepage on the terrain mesh
  (`rift.terrain_seepage.solve_terrain_transient`). The initial state is the
  steady solution with `water.seepage.boundaries`; each stage gives its
  complete boundary conditions (or keeps those before); the stability
  analysis uses the heads at the end of the last stage. Backward Euler,
  lumped storage (the setting that reproduces Slide2's transient models).
- `hydraulic.water_content` per material: `mv`, `van_genuchten` or `table`
  (required with transient, refused without).
- A warning states the time, the stages and the steps; the mesh check now
  also doubles the time steps.
- Example `brink/examples/transient_seepage_slope.yaml` (MCP resource
  `brink://examples/transient_seepage_slope`), skill section, 11 tests in
  `tests/test_transient_seepage_native.py`: unchanged boundaries keep the
  steady pore pressures, a long stage reaches the new steady state, F lies
  between the two steady states, validation messages. rift: 3 tests of the
  terrain transient, among them a sudden head rise against the erfc solution
  (within 2% of the rise). No factor-of-safety benchmark exists for
  transient pore pressures yet.

### Transient seepage verification (rift.transient) in the groundwater table
- rift now solves transient seepage (`rift.transient`: backward Euler,
  mass-conservative modified Picard, lumped storage; rift 4832f5a). The
  11 transient files of the Groundwater manual (#15-#21) are compared with
  Slide node by node at every stage end: #015 and #016 (5 files) match to
  1e-4, #020 agrees within 1%, #018/#019/#021_2 differ by 2-3%, #017
  (Simple water content) and #021_1 (time function) not run.
- What Slide does was read from its results: the deck's step count per
  stage, lumped storage, water-content tables against pressure (slope x
  gamma_w = m_v), edge inflows as increments. Rocscience question 49.
- `verification/groundwater_table.py` reads rift's `results_transient.json`:
  20 of 27 comparable files pass (before 14 of 18).

### Rejection rule for steep Spencer/GLE roots: tested, not adopted (issue #5)
- `lem.MP_THRUST_LAMBDA_REJECT` (default None, off): on a non-circular
  surface, reject a root with |lambda| above the value whose line of thrust
  lies outside the sliding mass on every boundary (new status
  `steep_lambda_thrust_outside`). It rejects the spurious #062 dry and #072
  case 2b Spencer roots on their surfaces, but with it on the search moved
  to a neighbouring #062 surface (lambda 5.95, 0.6043 against 0.999) and
  #072 case 2b rose only to 1.162 (published 1.632). The sign of lambda
  relative to the sliding direction does not separate the cases either.
  Kept off for diagnosis. Test: `tests/test_thrust_lambda_reject.py`.

### Slices per segment on non-circular surfaces follow Slide's rule (issue #1)
- Slices are shared among the segments of a non-circular surface by the
  Webster divisor method (each segment one slice, each further slice to the
  segment with the largest width / (slices + 0.5));
  `lem.NONCIRC_SLICE_ALLOCATION = "webster"`. It reproduces Slide's count on
  every segment of 60 of 86 Slide slicings (the rounding rule before: 49),
  among them the owner's queries #2346 (#091-2) and #2140 (#093-2). Circles
  keep the rounding rule.
- The 84 files with a non-circular critical surface were searched again:
  227 passing comparisons of 273 (before 225), 101 problems (before 100),
  246 within 1% (before 243). Large gains: #074, #108/#109, #073 Spencer.
  Large losses: #083 profile II GLE, #078 case 3b Spencer and #062 dry
  Spencer (0.6193, published 0.999: a spurious root with lambda 5.5 on a
  surface with 78.5 deg concave kinks, issue #5; both rules give it).
- Three regression values updated (vp009 on its critical surface, #091-2
  surface A Spencer 2.66815, the #072 case 2b thrust test pins the earlier
  rule). Test: `tests/test_slice_allocation.py`.

### Strength floor in Spencer and GLE: implemented and parked (issue #1)
- `lem.MP_STRENGTH_FLOOR` (default False): the base strength c l + N' tan
  phi floored at zero in the Spencer/GLE slice march, as Slide's slice
  query of #091-2 surface #3364 shows (compiled kernels `march_floor`,
  `e_scan_floor`; branch search `lem._mp_branch_roots`). It reproduces
  Slide on #3364, #4260 and #1952 but makes other wall surfaces worse;
  on #2346 and #2140 Slide's root is brink's unfloored one. Parked by the
  owner on 23 Dec 2026; results unchanged. Test: `tests/test_mp_floor.py`
  (the #3364 case is an expected failure while parked).

### Bishop on non-circular surfaces: a slice without base shear (issue #1, Bishop part)
- On a general surface a slice whose base strength is floored at zero now
  takes its normal force from vertical equilibrium without base shear,
  N' = (W - u l cos a) / cos a, as Slide does (observed on the owner's
  slice query of Slide's surface #3565 of #087-2; adopted 21 Dec 2026;
  `lem.GENERAL_FLOOR_VERTICAL_N`, Python and compiled paths). On a circle
  the normal force has no moment about the centre; on a general surface it
  has, so Bishop's F changes.
- On Slide's own surfaces of the walls #087-2 to #094-2 brink's Bishop was
  0.3-1.1% high (up to 9.5%) except on #091-2; now 0.001-0.020% (max
  0.83%). Slide's #3565: 1.10999 against 1.10994 (before 1.17556).
- Of the batch's 332 non-circular critical surfaces only four wall files'
  Bishop values change; the eight wall files were searched again. Bishop
  minima: #090-2 0.9713 -> 0.9691, #092-2 1.0388 -> 1.0320, #093-2
  0.9764 -> 0.9759, #094-2 0.9975 -> 0.9819; #087-2 0.9847 -> 0.9864 (the
  search misses the old surface, 0.9843 with the rule, by 0.17%). Other
  methods and the coverage counts (225 passing) unchanged.
- Spencer and GLE on these walls still scatter by about 2% (issue #1 open).
- Test: `tests/test_floor_vertical_n.py` (needs the #087-2 model file).

### A material boundary ending on a slip surface is a slice edge (closes #4)
- The crossing test of a polyline slip surface with a material boundary
  counted a polygon edge starting on the surface but not one ending on it,
  so the slicing depended on the order of the polygon's vertices. On
  Slide's #077 the optimiser found that case: its surface ran along the
  model base where the core/shell boundary ends; one slice took the
  core's strength across 12 ft of shell (Bishop 1.4277 on the base, 1.4608
  1e-6 ft above).
- Both directions now count (`lem._boundary_breaks`, compiled and Python;
  polyline surfaces only). Of the batch's 332 non-circular critical
  surfaces only the two #077 files changed. #077 piezometric line: Bishop
  1.4622 (published 1.478), Spencer 1.5675 (1.570). Totals unchanged (100
  problems, 225 of 273).
- Report tables regenerated from the current batch; their generators no
  longer put a space before % (`coverage_stats.py`, `groundwater_table.py`).
- Test: `tests/test_boundary_on_base.py`.

### No factor of safety without driving; reversed failure direction warned
- Found by the agent benchmark (issue #11, task C5): an agent's model with
  `failure_direction` reversed gave Bishop 7.2e15 and Spencer 7.0e15,
  reported as converged, on a shallow circle in the level ground at the
  toe that has almost no driving moment.
- brink's own analyses (grid search, given circles and polylines, the
  non-circular searches) now skip a surface whose total driving moment
  (circles) or driving force (non-circular surfaces) is below 0.1 kN m/m or
  kN/m: Slide's documented check -108, which the Slide verification batch
  has applied since 3 Dec 2026 (`lem.DRIVING_MIN`, `lem.driving_term`).
  Status `driving_below_limit`. Such surfaces had absurdly high factors of
  safety, so no minimum changes (the benchmark's correct model: Bishop
  1.26098 before and after); the Slide batch is unchanged.
- A stated `failure_direction` opposite to the direction in which the
  ground descends gives a warning naming the other setting (right for a
  passive wedge or a mass pushed uphill, otherwise a mistake).
- Tests: `tests/test_driving_check.py`.

### #105 Bishop explained: bedding-surface ties and slicing (issue #2)
- Slide (owner's run, `slide_runs/2026-12-16`) gives Bishop 0.98523 on
  brink's #105 UMO Bishop surface, where brink gave 0.96448: brink's
  surface is not lower, brink evaluated it 2.1% low. Slide's slice query
  shows equal base angles on all 50 slices and a different strength on
  two, both next to a bend of the bedding surface.
- Engine change (owner's decision): the bedding direction ties only where
  the shared vertex is the nearest point of both segments; otherwise the
  strictly nearer segment wins (`geometry.anisotropy_direction`; before,
  distances within 1e-9 x the coordinates' size counted as equal). With
  it and Slide's slice edges brink reproduces Slide on brink's surface and
  on Slide's two critical surfaces to 0.0004% or better.
- The other slice differs because Slide distributes slices over the
  segments by a rule that could not be determined. No criterion was found
  to predict when this matters, so every result of a model with
  `anisotropic_linear` and a `bedding_surface` carries a caveat (about 1%
  between programs; `analysis.ANISO_SURFACE_CAVEAT`).
- #105 rerun: UMO Bishop 0.9643 (still 1.2% below the manual), Spencer
  1.0795, GLE 1.0138 (pass); no other model uses this strength model.
- Tests: `tests/test_aniso_linear.py`, `tests/test_format_03.py`.

### Slide's Total Concave Angle: checked against Slide's own solutions (issue #6)
- `verification/total_concave_check.py` measures every surface of the
  owner's solved #087-2, #090-2, #091-2 and #094-2 (Optimize Surfaces with
  total and maximum concave angle 2 degrees; read at run time, not
  distributed). The Bishop, Spencer and GLE minima keep every concave
  angle at most 1.85 degrees, but in 10 of the 12 their concave angles sum
  to 2.4-12 degrees; 64-70% of the optimised surfaces exceed 2 degrees in
  that sum. Slide does not apply the total as a sum; no other reading
  tried that would act is obeyed either.
- No change to any result: the setting stays recorded and not applied
  (`APPLY_TOTAL_CONCAVE_ANGLE = False`), which is consistent with Slide on
  these files. Comments and the Rocscience question 29 updated.
- Tests: `tests/test_total_concave.py`; results:
  `results/total_concave_check.json`.

### `brink verify`: re-check a result from its input (closes issue #10)
- `brink verify RESULT.json MODEL.yaml [--surfaces-only] [-o OUT.json]`,
  `brink.api.verify(result, model)` and the MCP tool `brink_verify`.
  Checks that the model is the result's input (its SHA-256, as file bytes
  or as content), solves every converged method again on its recorded
  critical surface by the code path the analysis used (relative tolerance
  1e-8). Unless `--surfaces-only` is given, it runs the whole analysis again:
  status, factor of safety and critical surface of every method (1e-6, the
  surface to 1e-6 of the model width), reliability index, settings;
  warnings that differ are listed. Status `reproduced` (exit 0),
  `not_reproduced` or `input_mismatch` (exit 4), `invalid_result` or
  `invalid_input` (exit 1). A different brink version is a warning. It
  checks provenance and determinism, not the correctness of the method.
- MCP: verifications run as jobs like `brink_run` but never from the
  result cache, and their reports are not cached; job status gives `kind`.
- On the examples (ACADS 1(a) grid search, nailed slope, ACADS 1(a) path
  search) every factor of safety is reproduced exactly.
- Tests: `tests/test_verify.py` (circle, grid search with slope limits,
  tension crack, block search and FORM beta reproduced exactly; a changed
  factor of safety, a moved surface or a changed beta not reproduced;
  another model; exit codes),
  `tests/test_mcp_server.py`.

### Line-of-thrust warning for Spencer/GLE roots (closes issue #5)
- `lem.thrust_line`: where the interslice normal force acts on every slice
  boundary of an accepted Spencer/GLE root, from each slice's moment
  balance with the forces where the solvers' moment equation puts them.
  Its moment march closes on that equation to round-off (circles,
  non-circular surfaces, loads and supports).
- New warning (nothing rejected, no factor of safety changes): *the line of
  thrust lies outside the sliding mass on all N slice boundaries where it
  is defined*. Owner's decision of 16 Dec 2026 after a study of all 409
  critical Spencer/GLE solutions of the 15 Dec batch
  (`verification/thrust_line_study.py`, `thrust_line_rules.py`,
  `results/thrust_line_study.json`): every rejection rule tried also
  rejected solutions that match published values (thrust outside on any
  core boundary: 36 of 139; on most boundaries: 9; on all: 2, the
  infinite slopes #079 and #081). The warning fires on 17 of the 409,
  among them #015, #072 case 2b Spencer and #090-2 (non-circular, 7-45%
  below the published values).
- Tests: `tests/test_thrust_line.py`.

### Default concave-angle limit of optimised surfaces (issue #5, format 0.6)
- Format 0.6: the local optimisation of a non-circular search keeps every
  concave angle between adjacent segments at most 5 degrees unless the
  model sets `max_concave_angle` (`null`: no limit) or `convex_only` (0).
  5 degrees is the value Slide2 stores with its Maximum Concave Angle option
  and, as read from SLOPE/W's files, GeoStudio's driving-side tolerance
  (owner's decision: the same as the commercial programs). Formats 0.3 to
  0.5 keep no limit (results unchanged). Every non-circular result records
  the limit and its source (`search.max_concave_angle`,
  `max_concave_angle_source`).
- ACADS 1(a) path-search example as format 0.6: Spencer 0.9811 instead of
  0.9795 (+0.16%), GLE and Janbu corrected within 0.01%; with
  `max_concave_angle: null` identical to format 0.3. The limit acts on the
  optimiser's intermediate surfaces, so it can change a result even where
  the final surface is nearly convex.
- The Slide verification batch is unchanged: it follows each model file's
  own setting (off in most files, as Slide's default).
- Tests: `tests/test_concave_default.py`.

### Input format 0.6: reliability on non-circular surfaces
- `reliability` with a given polyline, block search, path search or
  particle swarm: FORM on the critical surface at the means (a polyline
  keeps the weak layers its search switched on); a search is run again at
  the design point with the same settings and seed; FORM is repeated on
  a surface that fails there (at most three times; the lowest beta
  governs), as for the grid search.
- New safeguard for every surface: the critical surface re-solved at the
  means must reproduce the reported F (relative 1e-9), otherwise the
  reliability result fails with a message.
- Tests: on a planar surface (Spencer, Janbu corrected) the limit state is
  linear in c and tan(phi) and FORM's beta equals the closed form to 1e-5;
  a path search with its design-point check; the format version
  (`tests/test_reliability_noncircular.py`). No benchmark with published
  values exists for this case.

### Input format 0.6: Sarma's method
- Method `sarma` with `analysis.sarma` (`boundary_angles`: bisector,
  vertical or per interior vertex; `optimize_angles`; `interslice_strength`:
  average, one value or per point): the engine's Sarma (1979) wedge solver
  (`brink.sarma`, verified on Slide's Sarma models) on a given polyline,
  alone or with the other methods on the same surface. Dry or with a water
  table (Hu = 1, ponded water); refused with searches, loads, seismic,
  tension cracks, supports, weak layers, Anisotropic Linear, r_u and
  seepage. Results carry `sarma_wedges` (boundaries, weights, forces,
  critical acceleration at F = 1, optimisation record); an inadmissible
  wedge system (tension) is a warning. The figure draws the wedges.
- `verification/sarma_native.py`: Slide's Sarma models #1 to #7 converted to
  this format equal the engine (`sarma_check.py`) on all 15 runs (9 on
  Slide's wedges, 6 with brink's angle optimisation); Slide within 0.09%.
  Tests: validation, the planar block in closed form for four boundary
  angles, Hoek's closed-form K_c = 0 at F, mirror symmetry, the format
  against the engine, optimisation (`tests/test_sarma_native.py`).

### Input format 0.6: cohesion varying with depth
- `cohesion_profile` in a material: `rate` (kPa/m, may be negative) and
  optional `datum`; c = cohesion + rate x depth, depth below the top of the
  material's own layer or below the datum (above it, depth 0). The engine's
  profile (`Material.cu_rate`/`cu_datum`, verified through the Slide batch).
  Validation: c must stay >= 0 over the material's height; not with
  `anisotropic_linear`, weak layers, undrained rapid-drawdown materials or a
  random cohesion in `reliability`. Shown in the property table and the
  figure legend.
- `verification/cohesion_profile_native.py`: #023, #031-1, #031-2, #073
  (imperial, converted to SI), #083 and #084 (cz-5, cz-10, cz-15) converted
  to this format equal the batch on its critical circle of every method (31
  values, relative differences below 1e-13). #031-1 can now be written in the format. #030 is
  not compared: Slide's specified circle needs Slide's "tension crack for
  reverse curvature" option, which the format does not have.
- Tests: validation; phi = 0 moment equilibrium against an independent
  integral (2e-5 to 4e-5 with 200 slices); a datum at a level layer top
  equals the layer-top profile; grid search (`tests/test_cohesion_profile.py`).
- The converter of the comparison scripts converts imperial models without
  supports to SI, tension cracks and the cohesion profile; the tables shorten
  the Duncan model names.

### Input format 0.6: rapid drawdown
- `rapid_drawdown`: `method` (army_corps_2stage, duncan_wright_wong,
  lowe_karafiath, b_bar), `water_table_after` (the level after drawdown;
  before: `water.water_table`) and `undrained_materials` (R envelope
  `cohesion_r` and `friction_angle_r`, or `b_bar`). The engine's staged analysis
  (`brink.drawdown.staged_analysis`, verified through the Slide batch) on
  every circle of a given circle or grid search, for Bishop, Spencer and GLE;
  saturated unit weights from the water table before drawdown. Refused with
  non-circular surfaces, other methods, distributed loads, tension cracks,
  supports, seismic loading, reliability and weak layers.
- Each method's result carries `rapid_drawdown_stages` (F of each stage,
  slices drained in stage 3); `settings.rapid_drawdown`; the stage of a
  failed solve is named in the status and message. Model figure: the water
  table after drawdown dashed; property and stage tables.
- `verification/drawdown_native.py`: Slide's #95 to #101 (13 models)
  converted to this format equal the batch on its critical circle of every
  method (39 values); Bishop within 0.09% of the published values. Tests:
  validation, B-bar without a level change equals the drained analysis, an
  undrained material off the surface gives the drained analysis after
  drawdown, the format equals the engine on hand-built grounds, grid search
  (`tests/test_drawdown_native.py`).
- `verification/geotextiles_native.compare` takes a converter, the methods
  compared and the table's count column.

### Input format 0.6: vertical seismic coefficient
- `seismic.kv`: a vertical force kv W at each slice's centroid, positive
  downward (as SLOPE/W's slice tables show for its positive coefficient);
  the horizontal force stays kh W. New in the engine (applied as point loads
  by brink.analysis; the grid search uses the full evaluator with it).
  Reported in `settings.seismic_kv` and the property table.
- Check: without water and kh, kv W equals unit weights (1 + kv) gamma in all
  five methods to 1e-9; signs on an undrained soil
  (`tests/test_vertical_seismic.py`). No Slide or SLOPE/W verification model
  allows a factor-of-safety comparison.
- GeoStudio reader: passes SLOPE/W's vertical coefficient on; a reason
  repeated for every reinforcement layer is listed once.

### Input format 0.6: piles
- `supports` of type `pile`: top and bottom, spacing, `failure_mode` shear
  (`shear_capacity`), efw (`equivalent_fluid_unit_weight`, `top_pressure`)
  or ito_matsui (`diameter`), `force_location` for the pressure modes,
  `application` active or passive (required). The engine's micro-pile; force
  along the slip surface against sliding.
- `verification/piles_native.py`: Slide's #054 and the four #106 scenarios
  converted to this format reproduce the batch within 1e-9 on the same
  circles. Tests: #054 written by hand, EFW and Ito & Matsui forces against
  hand calculations, validation (parameters per mode, diameter < spacing).
- Model figure draws piles.
- `verification/geotextiles_native.py`: the comparison is a reusable
  function (`compare`) and also converts piles and `.slmd` scenarios.

### Input format 0.6: geotextiles
- `supports` of type `geotextile`: two points (face end first), tensile
  strength, anchorage (none, face, embedded, both), optional connection
  strength, interface friction angle and adhesion, coverage, `application`
  active or passive (required), force direction. The engine's geosynthetic
  (Slide2 help; verified through the Slide batch).
- `verification/geotextiles_native.py`: Slide's #087-1, #092-1 and #094-1
  converted to this format reproduce the batch exactly on the same circles.
  #031-1 cannot be written in the format (undrained strength rising with
  depth); the converter refuses such materials.
- Problem reports: #103-#109 (multi-scenario `.slmd` files) got no model
  figure because the report generator checked the scenario's virtual file
  name for existence; fixed. Figure errors are now printed.

### Input format 0.6: anchors
- `supports` of type `anchor`: head, inclination, length, spacing, tensile
  (and plate) capacity, optional bond strength with a bond length from the
  tip (else end-anchored), `application` active or passive (required),
  `force_direction` parallel, tangent or bisector. The engine's grouted
  tieback (verified through the Slide batch).
- `verification/anchors_native.py`: Slide2 Verification #85 (active and
  passive) re-encoded in SI reproduces the batch to 1e-8 on the same circles.
- GeoStudio reader: concentrated, not F-dependent SLOPE/W anchors become
  active anchors (`Reinforcement with Anchors` 2: +0.02%, anchor forces 300
  kN/m as SLOPE/W's); distributed or F-dependent forces, shear, nails and
  geosynthetics refused.
- Model figure draws nails and anchors; the support-force table names both.
  Model and result figures are saved with a tight bounding box (the title and
  legend of a tall model were cut off).
- Region coverage check: a test point on a region's edge (a vertical wall
  face at a sampled x) counts as covered (was a false "in no region").

### Input format 0.6: tension cracks
- `tension_crack`: a `depth` below the ground or a `line` (the bottom of the
  crack zone); `water` required: `dry`, `full`, `pore_pressure`,
  `{fraction}`, `{depth}` or `{level}`; optional `unit_weight_water`. The
  engine's crack (verified through the Slide batch, #002 and #056); new in the
  engine: a crack filled to a fraction of its depth.
- The analysis of native models now applies the crack water force and
  refuses a surface wholly inside the crack zone (`inside_crack_zone`), as the
  grid search's own evaluation always did; each critical surface reports its
  `tension_crack` (x, depth, water force). Model and result figures draw it.
- GeoStudio reader: crack lines (dry, full, partly filled) converted; no
  crack where the file has no `TensionOption` (five analyses had been refused
  for a crack they do not have); the angle option refused. 40 of 176 SLOPE/W
  analyses compared: 38 within 0.2%, one 0.57% (0.05% with SLOPE/W's slice
  edges), one without a GLE solution.

### Input format 0.6: point loads and the failure direction
- `loads` items of `type: point` (`point`, `magnitude` kN/m, `direction`
  counter-clockwise from +x, default 270). A point load acts on a slip surface
  only if it lies over the sliding mass or on a vertical face above the exit
  point (a wall); one beyond the surface's ends is left out (the solvers would
  have put it on the end slice).
- `analysis.failure_direction` (`auto`, `left_to_right`, `right_to_left`):
  states which way the mass moves instead of guessing it from the steepest
  ground segment. A warning on level ground without it; every result reports
  `settings.failure_direction` (used, source).
- Model figure: distributed and point loads drawn as arrows; the property
  table lists point loads.
- Corrected the schema text of distributed loads: the intensity is per
  horizontal metre (as the engine has always applied it), not per metre of
  loaded length; on level ground the two are the same.
- GeoStudio reader: point loads (SLOPE/W's `Direction` is where the load comes
  from), surcharges (unit weight times the height of the surcharge line above
  the ground; vertical or normal), the failure direction (from
  `DirectionOfSlip` or the order of SLOPE/W's slice table); analyses with
  partial (design) factors are refused. `gsz.input_check` also compares the
  surcharge force on every slice. 32 of 176 SLOPE/W analyses now convert: 31
  agree within 0.2% (30 within 0.1%); on one (a 37 m wall, lambda 1.88)
  brink's GLE finds no solution.
- First factor of safety with seepage against another program:
  `verification/seepage_stability_007.py`, Groundwater #007 with strength
  added, solved in Slide2 by the project owner: within 0.05% with Slide's pore
  pressures and within 0.3% with brink's own seepage solution on the critical
  circles.

### Input format 0.5: finite-element seepage
- `water.seepage`: pore pressures from a steady saturated-unsaturated
  seepage analysis, solved by rift (`rift.terrain_seepage`, on rift's
  terrain-following quadrilateral mesh; each element takes the material at
  its centre). Each material gets `hydraulic` (ks, kratio, angle; constant,
  van Genuchten, Gardner or a table). Boundaries are named by where they act
  (`left`, `right`, `ground`, `base`, narrowed by `x` or `y`): `total_head`,
  `seepage_face` or `infiltration`; all others are no-flow. u = gamma_w (h -
  y) where positive (no suction strength). A water table derived from the
  solution sets the saturated unit weight and ponded water.
- Every result with seepage carries a mesh check: the problem is solved again
  on a mesh of half the element size and the largest change of pore pressure
  is reported as a warning.
- Without rift, or without convergence, the model is refused with a message.
- Checks: no flow (equal side heads) gives exactly the factors of safety of a
  horizontal water table; Groundwater manual #002 and #007 re-encoded in this
  format agree with Slide's heads (mean difference 6e-4 and 2.4e-3 of the
  head range on the finest mesh; `verification/seepage_native.py`).
- Example: `brink/examples/seepage_slope.yaml`; the agent skill describes the
  input and what to ask the user.

### GeoStudio reader (interoperability)
- `brink.gsz` reads a GeoStudio project (`.gsz`) and turns a SLOPE/W analysis
  into a brink model (format 0.4) analysed on SLOPE/W's critical slip
  surface: geometry; Mohr-Coulomb and undrained materials; a piezometric
  line or r_u (followed through SLOPE/W parent analyses); kh; the method
  (Ordinary, Bishop, Spencer; Morgenstern-Price as GLE). Anything brink
  cannot express is refused with every reason listed, never dropped.
  `gsz.input_check` compares the converted model with SLOPE/W's own slice
  table (ground level and pore pressure per slice).
- `verification/run_geostudio.py` compares brink with the GeoStudio 2023.1
  example files (not redistributed): 24 of 176 SLOPE/W analyses convert; all
  24 agree within 0.2% (22 within 0.09%). The remaining 0.01-0.1% on circles
  is SLOPE/W's moment arm of the base shear (the perpendicular distance to
  the chord, shown on the hand-calculation file; brink and Slide use R).

### Spencer and GLE on a planar surface
- Found by the GeoStudio comparison: on a single plane (all slice bases
  parallel) Spencer and GLE gave `no_root_in_range` (or `not_converged`
  when round-off in the base angles created spurious brackets): force
  equilibrium fixes F there for every λ, so λ cannot be solved for each
  trial F. Now F is solved from force equilibrium and λ from moment
  equilibrium at that F (`lem._mp_parallel_bases`), with the usual
  admissibility checks and a warning naming the route. SLOPE/W's planar
  example: 2.612713 against 2.612679. Slide's #048 and #053 (13 files) now
  have Spencer and GLE values (equal to Janbu's on a plane); every other
  value of those files is unchanged.

### Input format 0.4
- `seismic: {kh: ...}`: pseudo-static horizontal seismic coefficient, a force
  kh·W at each slice's centroid in the direction of sliding, in every method
  and every search. No vertical coefficient.
- `water.hu: parallel_seepage` is the new name of format 0.3's `auto`
  (still read; with a warning in format 0.4).

### Spencer and GLE solver
- λ at a trial factor of safety no longer depends on the λ of the previous
  trial value: the λ scan always starts at 0 and stops at the first pole on
  each side (a root beyond a pole has a negative slice denominator
  1 + λ f P and is not admissible). Before, E(λ) = 0 having several
  roots, the solver's residual at one F depended on the trial values visited
  before it; the non-circular optimiser found surfaces on which that
  happened to give a low root (#085 active support: Spencer minima of
  1.10001, 1.20000 and 1.25000 with seven seeds, values sitting just above
  trial points).
- Where λ switches branch between two trial values of F, the switch is
  located by bisection and each side is searched for a root on its own (the
  same treatment as the edge of a region without solutions).
- The non-circular search rejects a new Spencer/GLE minimum whose value
  changes when the trial values of F are shifted (by ¼, ½ and ¾ of a step)
  or refined (four times as fine); the record counts the rejections.
- Every reported Spencer/GLE solution carries its equilibrium curves
  F(λ) for moment and for force equilibrium (`equilibrium_curves` in the
  result) and a warning when they cross more than once or touch near the
  solution (GeoStudio's criterion of an unambiguous cross-over). Nothing is
  rejected by this check. `brink run --lambda-figure` draws the curves.
- An optional limit on |λ| (`brink.lem.MP_LAMBDA_MAX`, status
  `lambda_outside_range`), off by default. A limit of 1.0 was tried and
  withdrawn: critical circles with reinforcement that match the published
  values have |λ| from 1.3 to 5.9 (#043, #087, #089, #090, #093, #094); the
  batch with the limit turned six verdicts from pass to flag. A minimum
  interslice strength ratio of 0.5 was withdrawn for the same reason (33
  good non-circular solutions fall below it). Known consequence: #072 cases
  2a/2b give non-circular Spencer minima of 0.855 and 0.906 with λ 1.61 and
  5.33 (published 1.382 and 1.632; the verdict uses the circular files). The
  admissibility of such steep roots is open (issue #5).
- Speed: the bisection of an apparent branch switch of λ(F) stops as soon
  as λ agrees across the interval (`MP_BRANCH_JUMP_FINAL`) instead of going
  on to 1e-9; it took 44-83% of the moment evaluations on #043, #085 and
  #015 and its outcome is unchanged. Full batch: every number of the 283
  per-file results identical, wall time 8.3 h -> 6.1 h (7 processes). The
  planned alternative, the poles of E(λ) computed directly, was withdrawn:
  E(λ) can cross zero twice before the first pole.

### Verification
- Slide2 Verification Problem #4 (kh = 0.15) in brink's own input
  (`verification/models/vp004.yaml`): the batch's values and critical circles
  exactly (Bishop 1.0155, Spencer 0.9913, GLE 0.9886, Janbu corrected 0.9651;
  published 1.016, 0.991, 0.989, 0.965).

### Importer
- A vertical seismic coefficient (`seismicv`) was taken as the horizontal one
  when it was the larger; it is now kept apart and the batch skips such a
  model. No verification model has one.

## 0.3.0 — 2026-12-12

brink is a developing engineering tool under verification; it does not
replace qualified engineering judgement or independent review.

### Input format 0.3 (issue #8)
- Non-circular slip surfaces in brink's own input: a given polyline
  (`type: polyline`), block search, path search and particle swarm, each with
  slope limits, Convex Surfaces Only, a seed and local optimisation
  (`optimize`, default on; random walk, vertex refinement and BOBYQA).
- `weak_layers` (polylines with their own material) and
  `analysis.weak_layer_handling` (`automatic` or `snap`).
- Anisotropic Linear strength: `anisotropic_linear` in a material, with a
  bedding angle or a bedding surface.
- `analysis.axis`: moment point of Bishop and Ordinary on non-circular
  surfaces (without it they are refused with a validation message).
- Validation messages for the new keys; figures draw polylines, weak layers,
  block-search objects and the axis; tables name anisotropic materials and
  weak layers; the job estimate covers non-circular searches.
- Example `brink/examples/acads_1a_noncircular.yaml` (MCP resource
  `brink://examples/acads_1a_noncircular`); the agent skill and the MCP
  instructions describe the new input and how to report a random search.
- `loads`: distributed surface loads (two points on the ground, intensities
  varying linearly, direction); they enter every method, in grid and
  non-circular searches alike.
- `water.hu`: Hu of the water table, a number or `auto` (cos² of the water
  table's inclination).
- Formats 0.1 and 0.2 are read unchanged.

### Verification
- Slide2 Verification Problem #9 in brink's own input
  (`verification/models/vp009.yaml`: block search, weak band, Auto Hu, two
  distributed loads). It gives the batch's values on the batch's critical
  surface (Spencer 0.7617, GLE 0.7280, Janbu corrected 0.7434; published
  0.760, 0.720, 0.734).

### Speed
- Spencer/GLE: the λ scan marches 8 steps at once (`_kernels.e_block_p`).
  The results are bit-for-bit those of one march per step (tested). The λ
  solve is about 1.8 times faster.
- The local optimisation of a non-circular search runs one process per
  method (`BRINK_WORKERS` caps the number). The methods are independent, so
  the results are the same.

### Engine
- The non-circular search moved from the verification batch to
  `brink/ncsearch.py`; the batch calls it. Five non-circular batch files
  (block, path, particle swarm, weak layers) give identical results before and
  after.
- One BLAS thread: the optimised non-circular values depended on the number
  of BLAS threads (in the 7th digit, so from one computer to another). brink
  now always uses one, as the verification batch did.

## 0.2.0 — 2026-12-12

brink is a developing engineering tool under verification; it does not
replace qualified engineering judgement or independent review.

The new engine features below are in the library and are exercised by the
verification batch on Slide's model files; they are **not yet in brink's own
input format** (schema 0.2 is unchanged; issue #8).

### Engine
- Sarma's method: non-vertical slices (Sarma 1979, `brink.sarma`) with an
  angle optimisation over admissible wedge systems; vertical slices
  (Sarma 1973, `brink.sarma73`).
- Pile supports: lateral pressure after Ito & Matsui (1975) and equivalent
  fluid weight (`brink.supportcap`); pile shear per unit width.
- Weak layers (`brink.weaklayer`): documented clipping rules, snap and
  automatic case generation.
- Anisotropic Linear strength (strength varying linearly with the angle to an
  anisotropy surface).
- Finite-element pore pressures from rift (steady seepage) and unsaturated
  strength (phi_b).
- Tangent support forces; supports crossed by non-circular surfaces handled
  exactly.

### Search
- Non-circular: block search with multiple groups and downward projections;
  a particle swarm (`brink.pso`) with free vertex spacing; vertex refinement
  of the Monte-Carlo optimiser; a BOBYQA polish (`brink.bobyqa`, brink's own
  implementation of Powell 2009); every method evaluated on every method's
  critical surface; a slice edge at every surface vertex.
- Optimize Surfaces Maximum Concave Angle applied; the undocumented Total
  Concave Angle is read and recorded but not applied (issue #6).

### Verification
- Slide's multi-scenario `.slmd` files (#103–#109) are read.
- Separate tables for the Sarma (9 problems) and Groundwater (via rift)
  verification manuals; hand calculations #110 and #111.
- Slope Stability manual (primary model file per problem; acceptance
  |d| <= max(0.005, 0.5% of the published value)): 100 problems and
  225 of 273 method comparisons pass (v0.1.0: 95 problems, 214 of 256).
  Open items are GitHub issues #1–#7 and `report/overview.pdf`.

### Performance
- One BLAS thread per worker process in the batch and in the MCP job pool:
  with OpenBLAS's default every worker started a thread per core and a
  134×134 matrix inverse took 2.6 s instead of about 10 ms.

### Repository
- Manuscripts are kept out of the repository until publication.

## 0.1.0 — 2026-12-03

First public release. brink is a developing engineering tool under
verification; it does not replace qualified engineering judgement or
independent review.

### Engine
- Two-dimensional limit-equilibrium methods of slices: Ordinary (Fellenius),
  Bishop simplified, Janbu simplified and corrected, Spencer,
  Morgenstern–Price / GLE (half-sine), Corps of Engineers #1 and #2,
  Lowe–Karafiath; every solver returns a status and a factor of safety only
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
  circular grid search with optional multi-start local refinement and a
  reliability section (FORM with a search check at the design point and an
  optional Monte Carlo and importance-sampling checks). Format 0.1 models
  are read unchanged.
- Markdown tables of every result (`brink run --tables`, `brink.api.tables`,
  returned by the MCP server with each result).
- Analyses as jobs in the MCP server: `brink_run` returns the result within
  `wait_seconds` or a job id (`brink_job_status`, `brink_job_result`,
  `brink_job_cancel`), sends progress notifications while it waits and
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
