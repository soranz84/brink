# Rapid drawdown and finite-element seepage

A plain water table or r_u is in `brink schema basic`. Keys: `brink schema water`,
`rapid_drawdown`, `seepage`. The Hu coefficient is in `loads.md`.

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
