# Verification

[README](https://github.com/soranz84/brink/blob/main/README.md) · [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md) · [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md) · [Verification](https://github.com/soranz84/brink/blob/main/docs/verification.md) · [Development](https://github.com/soranz84/brink/blob/main/docs/development.md)

Every comparison is listed in `report/overview.pdf`, which each [release](https://github.com/soranz84/brink/releases/latest) carries as `brink-verification-overview.pdf`.

## Verification so far

**VP1 — ACADS 1(a), homogeneous slope** (detailed study of 25 Nov 2026: `report/progress-2026-11-25-vp01.pdf`; current result: `report/vp001.pdf`)

| Method (published) | brink | Δ |
|---|---|---|
| Bishop 0.987 | 0.9864 | −0.0006 |
| Spencer 0.986 | 0.9856 | −0.0004 |
| GLE 0.986 | 0.9855 | −0.0005 |
| Janbu corrected 0.990 | 0.9915 | +0.0015 |
| Grid-search Bishop | 0.9868 | −0.0002 |

**VP2 — ACADS 1(b), water-filled tension crack** (detailed study of 25 Nov 2026: `report/progress-2026-11-25-vp02.pdf`; current result: `report/vp002.pdf`)

| Method (published) | brink | Δ |
|---|---|---|
| Bishop 1.596 | 1.5948 (grid 1.5939) | −0.001 |
| Spencer 1.592 | 1.5908 | −0.001 |
| GLE 1.592 | 1.5913 | −0.001 |
| Janbu corrected 1.489 | 1.5127 | +0.024 |

**VP3 — ACADS 1(c), three-layer slope** (detailed study of 25 Nov 2026: `report/progress-2026-11-25-vp03.pdf`; current result: `report/vp003.pdf`)

| Method (published) | brink | Δ |
|---|---|---|
| Bishop 1.405 | 1.4038 (grid 1.4074) | −0.001 |
| Spencer 1.375 | 1.3736 | −0.001 |
| GLE 1.374 | 1.3722 | −0.002 |
| Janbu corrected 1.357 | 1.3772 | +0.020 |

Janbu corrected is the one method landing outside 0.5% on two of the three
cases; see the reports §5. It is a semi-empirical correction-factor issue and is
not tuned away.

Two engine defects found by VP3 and fixed (both covered by tests):
slice edges now align to material boundaries (slice-count sensitivity fell from
1.5% to 2e-5) and the Morgenstern–Price solver is seeded from Bishop.
(An earlier version of this README said the Morgenstern–Price solver also
rejected roots with a tensile base normal.  That check unpacked the wrong
quantity and never ran; since 27 Nov 2026 it runs and records a tensile N' as a
*warning* on the solution, see "Solver contract" below.)

## Verification campaign against the Rocscience Slide2 set

`verification/run_slim_batch.py` reads the published `.slim` model files and
drives brink from the same numerical inputs Slide used (vertices,
triangulated materials, water table, grid box, radius increment).  All results
live in one folder, `report/`: `overview.pdf` is the campaign summary with the
problem-by-problem ledger (each row links to its report), `vpNNN.pdf` is one
standalone report per problem and `progress-<date>.pdf` are the dated
progress reports.  `report/figs/` and `report/tables/` hold generated inputs.
The repository keeps the LaTeX sources only; the PDFs are built by the
`reports` GitHub Actions workflow: download them from the latest run of that
workflow (artifact `verification-reports`) or from the assets of a release
or compile them locally (`cd report && latexmk -pdf overview.tex`).

    python verification/run_slim_batch.py --dir <slim dir> --jobs 8 --supported-only --resume
    python verification/make_reports.py
    cd report && for f in *.tex; do latexmk -pdf -interaction=nonstopmode $f; done && latexmk -c

Status (batch of 15 Dec 2026; #105 rerun on 16 Dec and the 84 files with a
non-circular critical surface searched again on 23–24 Dec, the 166 with a
circular one on 29 Dec, 98 of the non-circular ones again on 30 Dec; brink 0.3.0): 283 model files across 109 of
the manual's 111 problems (#103–#109 as multi-scenario `.slmd` files; #110
and #111 have no model file and are checked by hand calculation); 274 files
analysed, 9 refused for a feature brink does not have (never approximated).
With the ledger's rules (one primary model file per problem, the same surface
type as the published value, acceptance |Δ| ≤ max(0.005, 0.5%)) **101
problems pass** and **229 of 273 method-level comparisons** pass; 5 problems
are flagged.  The open items are GitHub issues #1–#7; every comparison is in
`report/overview.pdf` (with the problem-by-problem ledger) and
`report/vpNNN.pdf`.  Separate tables cover the Sarma (non-vertical and
vertical slices) and Groundwater verification manuals.

## How the campaign treats searches, solvers, supports, water and the failure direction

**Per-method search.** In a grid search each method reports its own minimum
over the grid, as Slide does: Bishop, Fellenius and Janbu corrected on every
circle; Spencer and GLE on every circle whose Bishop F is within 25% of the
Bishop minimum (checked to give the same minima as all circles on nine
models, `verification/check_mp_screen.py`).  A full batch takes about 1 h
(30 Nov 2026; 4-core laptop, numba, 8 workers, slowest models first; #44 alone
takes 53 min).  The radii at each centre follow the Slide2 help
(Grid Search): from the distances to the slope surface (the ground between the
slope limits), Radius Increment + 1 circles, the range trimmed by 5% at each
end as in Slide's output (adopted 30 Nov 2026; with two sets of slope limits:
no trim, from reaching both sets to ending within both; equal to Slide's radii
at all 441 centres of three solved models); `verification/progress.py` shows a progress bar.  Models
that Slide solves with auto-refine or slope search mostly carry no grid; they
are searched on a centre grid synthesised from the slope (`synth_grid`), a
different search over the same circular mechanism.  (Until 28 Nov 2026 the
reinforced ones, #85–#94, went to a planar-wedge sweep instead; withdrawn.)
Slide's search method is read from the `circularsearch:` key
(`SlimModel.circular_search`).

**Auto Refine search.** `brink/autorefine.py` implements Slide's
circular Auto Refine search as its online help documents it (equal divisions
along the slope, circles through division midpoints with tangent angles at
k/n of the chord-to-vertical range, best 50% of divisions kept per
iteration), plus an in-model and a failure-direction check.  The documentation does not
fix how divisions are ranked or how non-adjacent kept divisions are joined.
Until 30 Nov 2026 the batch did not use it (on 31 models it met the
acceptance rule on 6, the synthesised grid on 15;
`verification/check_autorefine.py`, report `progress-2026-11-28c`).  Since
30 Nov 2026 it is used (`USE_AUTO_REFINE = True`) with ranking rules the
project owner adopted from small solved Slide runs; they are marked as
observed, not documented, in the overview report.

**Solver contract.** Every solver returns `nan` when it has no admissible,
converged answer: no driving mass, no convergence within `max_iter`, F ≤ 0 or
collapse onto the trivial root F = 0.  The grid search never selects such a
value and the reports print *rejected* rather than a number.

Each method also has a `*_solve` form (`bishop_solve`, `fellenius_solve`,
`janbu_simplified_solve`, `janbu_corrected_solve`, `morgenstern_price_solve`)
returning `Solution(F, status, iterations, warnings)`.  `status` is a
`SolveStatus` saying *why* a solve failed (`no_driving_mass`, `not_converged`,
`non_positive_F`, `trivial_root`, `m_alpha_nonpositive`, `no_root_in_range`,
`admissibility_unchecked`, `invalid_geometry`, `mp_denominator_below_0.2`);
`STATUS_MESSAGES` gives the
plain-language text for agents and reports.  `F` is `nan` unless the status is
`converged`.  A converged Morgenstern–Price solution with a tensile effective
base normal on some slices carries a warning rather than being rejected (the
published VP1 GLE circle has N' = −0.03 kN/m on its crest slice).  It is
rejected (`mp_denominator_below_0.2`) when, at the root, a slice's
base-normal denominator D = m_α + λf(cos α tan φ/F − sin α) is below 0.2,
the Whitman & Bailey (1967) m_α limit extended with the interslice
inclination: such roots are artefacts of the force march (N' of millions of
kN/m) and a per-method minimum otherwise seeks them out.  On circles a root
with D < 0.2 is still accepted when m_α itself is at least 0.2 on every slice
(at the root and at the Janbu simplified F) and min D ≥ 0.5 min m_α; the 0.5
is brink's own choice, not a published limit.  Also on circles only, a slice
whose strength c·l + N′ tan φ would be negative carries no base shear in
Spencer and GLE (`lem.MP_STRENGTH_FLOOR`), as in Bishop, Janbu and Ordinary.
The solver also
checks moment equilibrium at the returned root.  The batch
records every method's status and the per-circle status counts of the search
and the per-problem reports state why a model has no admissible surface.

**Support force application.** Slide models declare each support *active* or
*passive* (`fa: 0` / `fa: 1`, confirmed on #85's active and passive cases).
Following the definitions in the Slide user's guide (support tutorial): an
active support is an external force on the slice whose base it crosses; a
passive support contributes its normal component as a force and its
tangential component T_S as extra base shear resistance, mobilised with 1/F
like cohesion.  Both are checked against the rigid-block closed form
(`tests/test_support_application.py`).  Until 27 Nov 2026 every support was
treated as active.

**Search focus.**  A focus point declared in the model makes every trial
circle pass through it; a focus line marked tangent makes every circle tangent
to it (Slide2 verification manual #20, #37, #59).  Ignored before 27 Nov 2026,
which let the search reach circles the model excludes (#028, #077, #079 ...).

**Ponded water.**  Water standing above the ground surface (reservoir,
ponding) presses on the slope with p = γw (y_w − y), normal to the ground.
`lem.ponded_loads` applies it per slice (vertical γw h_w b, horizontal
γw h_w g′ b at the slice top); the base pore pressure comes from the same water
table.  Check: the total-stress analysis equals a dry analysis with buoyant
unit weight below the water level — to 1e-4 for Bishop and Janbu (exact in the
limit), 0.2% for Spencer/GLE, whose interslice assumption acts on total
rather than effective interslice forces (`tests/test_mirror_and_ponded.py`).

**Horizontal forces on right-facing slopes (fixed 27 Nov 2026).**  On a slope
descending to the right, Bishop, Fellenius, Spencer and GLE applied every
horizontal force — seismic, water in a crack, horizontal loads, active
supports — with the wrong sign (moment arm and the Morgenstern–Price force
balance).  Left-facing slopes, including VP1–VP4, were correct.  Found by a
mirror test: a slope and its mirror image must give the same F.

**Failure direction.** The sliding direction is the model's declared
`direction:`; the geometric guess (steepest ground segment) is only a
fallback.  The guess was wrong on 35 of the 250 models before 27 Nov 2026.  Before 27 Nov
2026 some of these were reported as results; see
`report/progress-2026-11-27a.pdf` and
`verification/compare_batches.py` for the model-by-model effect.

    python verification/compare_batches.py OLD.json results/slim/batch.json report/tables/admissibility_diff.tex
    python verification/coverage_stats.py      # writes report/tables/coverage.tex, passes.tex
