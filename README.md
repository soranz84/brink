<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/soranz84/brink/main/docs/logo/brink-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/logo/brink-logo.svg" alt="brink: limit-equilibrium slope stability" width="480">
  </picture>
</p>

<!-- mcp-name: io.github.soranz84/brink -->

# brink

[![tests](https://github.com/soranz84/brink/actions/workflows/tests.yml/badge.svg)](https://github.com/soranz84/brink/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/soranz84/brink/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24822380.svg)](https://doi.org/10.5281/zenodo.24822380)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)
![input format 0.6](https://img.shields.io/badge/input%20format-0.6-257de0)
![MCP server](https://img.shields.io/badge/agents-MCP%20server%20%2B%20skill-6a4ce2)
![verification](https://img.shields.io/badge/Slide2%20manual-229%20of%20273%20within%200.5%25-00b894)

**Slope stability you can hand to an AI agent and check afterwards.**
brink computes factors of safety by limit equilibrium (Ordinary, Bishop,
Janbu, Spencer, GLE, Sarma), searches for the critical slip surface and
reports every result with its solver status, warnings, settings and input
hash, so that an agent cannot quietly present a failed analysis as a number.

(Called SlideVibes until 3 December 2026; the Python package is now `brink`,
the distribution `brink-slope`.)

An open-source limit-equilibrium (LEM) slope-stability engine, built from scratch
and verified against the published verification problems of commercial software.
The first verification target is **Slide Verification Problem #1** (the ACADS 1(a)
homogeneous slope); see `report/` for the verification report.

> **Status.** Research code under verification. Not yet certified for design
> use. See `report/overview.pdf` for exactly what has and
> has not been verified, problem by problem.

<p align="center">
  <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/verification_058_tieback_wall.png" alt="brink: critical circle of Slide verification problem 58, a retaining wall with eight materials, a water table and grouted tiebacks" width="56%">
  <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/verification_091_geotextile_wall.png" alt="brink: critical circle of Slide verification problem 91, a stepped wall reinforced with geotextiles" width="43%">
</p>

*Two verification problems as brink analyses them (brink's own figures,
drawn from the re-encoded models): left, #58, a retaining wall in eight
materials with a water table and grouted tiebacks (Bishop 1.149, published
1.147); right, #91, a geotextile-reinforced wall (Bishop 0.983, published
0.985).*

## At a glance

<table>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_grid.png" alt="brink result: ACADS 1(a) grid search with the critical circle of each method"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_noncircular.png" alt="brink result: optimised non-circular path search on ACADS 1(a)"></td>
</tr>
<tr>
<td><b>Circular search.</b> ACADS 1(a) with a centre grid: each method's own
critical circle, the slices of the governing one, F in the legend (Bishop
0.986; published 0.987).</td>
<td><b>Non-circular search.</b> The same slope with an optimised path
search. The one warning is the standard one for a random search: run it
again with another seed.</td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_nails.png" alt="brink result: slope with four rows of passive soil nails and the critical circle"></td>
<td><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_lambda.png" alt="Spencer and GLE equilibrium curves F(lambda) with a single crossing"></td>
</tr>
<tr>
<td><b>Reinforcement.</b> Passive soil nails on the critical circle; the same
model also runs a FORM reliability analysis.</td>
<td><b>Every Spencer/GLE result carries its equilibrium curves.</b> A clear
solution is a single crossing, as here; curves that touch or cross again
are flagged.</td>
</tr>
</table>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_verification_dark.png">
    <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_verification.png" alt="229 of 273 published factors of safety of the Slide2 verification manual reproduced within 0.5% or 0.005; most of the rest within a few per cent" width="92%">
  </picture>
</p>

*brink against every published factor of safety it is compared with in the
Rocscience Slide2 Slope Stability Verification Manual (one dot per method
and problem, computed by brink from the numerical inputs of each model
file; the files themselves are not distributed). Every difference
is listed in `report/overview.pdf` with its explanation where one was
found; the open ones are GitHub issues.*

## How an agent uses brink

```mermaid
flowchart LR
    U(["You describe the slope"]) --> A["Agent with the brink skill"]
    A -- "brink_validate" --> V{"valid?"}
    V -- "no: each issue with where and how to fix it" --> A
    V -- "yes" --> P["brink_plot_model<br/>you check the geometry"]
    P --> R["brink_run<br/>F only where converged,<br/>warnings, input hash"]
    R --> O(["Report with status,<br/>warnings and limits"])
    O -. "anyone, later" .-> C["brink_verify<br/>same input, same numbers?"]
```

The skill (`skills/brink/SKILL.md`) tells the agent never to invent soil
data, to show you the model before running it, to report a factor of
safety only for methods that converged and to pass on every warning; the
results make that possible, because they never contain a bare number. An
agent benchmark (`experiments/agent_sessions`) checks this with scripted
tasks, such as a method that does not converge, a result a colleague
tampered with or a question that tempts the agent to call a slope safe.


## What is here

```
brink/           the package
  geometry.py        ground surface, materials, circular trial surfaces
  lem.py             Fellenius, Bishop simplified, Morgenstern-Price (Spencer / GLE)
  gridsearch.py      Slide-style centre-grid + radius search for the critical circle
  model.py           YAML input: loading and validation (schema/model.schema.json)
  analysis.py        runs a model; results with status, settings, warnings, hash
  cli.py             `brink validate | run | plot | verify | schema | mcp`
  verify.py          re-checks a result from the input it records
  examples/          models in brink's input format (our own re-encodings)
verification/
  run_vp01.py        reproduces Slide Verification Problem #1 end-to-end
  run_vp02.py        reproduces Slide Verification Problem #2 (tension crack)
  run_vp03.py        reproduces Slide Verification Problem #3 (three layers)
  make_figures_vp01.py / _vp02.py / _vp03.py
tests/               pytest suite (identities + published-value checks)
report/              LaTeX report of the verification study
results/             machine-readable results (JSON) used by the report
```

## Quick start

Give your agent brink as a tool (needs [uv](https://docs.astral.sh/uv/)):

```bash
uvx brink-slope --version                        # once: downloads brink
claude mcp add brink -- uvx brink-slope mcp      # Claude Code
```

The first command matters: the download can take more than a minute and an
agent may give up on a server that does not answer within 30 s. Later starts
take a few seconds.

Other MCP clients run the command `uvx brink-slope mcp`. For the command line
and Python:

```bash
pip install brink-slope
```

To work on brink itself, clone the repository and run:

```bash
pip install -e .[dev]
python -m pytest tests/ -q
python verification/run_vp01.py        # ~20 s grid + a few minutes of Spencer/GLE
```

### Command line (input format 0.6)

brink's native input is a YAML file validated against a JSON Schema
(`brink/schema/model.schema.json`; print it with `brink schema`, a short
guide with `brink schema basic`). Every
command writes JSON, so an agent can read it:

```bash
brink validate brink/examples/acads_1a.yaml     # every problem found, with where and how to fix it
brink plot brink/examples/acads_1a.yaml -o model.png                     # the input
brink run brink/examples/acads_1a.yaml -o result.json --figure result.png --tables result.md
cat model.json | brink run -              # the model from stdin (YAML or JSON)
brink verify result.json brink/examples/acads_1a.yaml   # same input, same numbers?
```

`brink verify` re-checks a result without trusting the session that made
it: the model must have the SHA-256 the result records; every method is
solved again on its recorded critical surface (relative tolerance 1e-8);
the whole analysis, search included, is run again and compared (status,
factors of safety and surfaces to 1e-6, reliability index, settings;
`--surfaces-only` skips this part). The answer is `reproduced` (exit 0) or
`not_reproduced` / `input_mismatch` (exit 4), with every comparison. It
checks provenance and determinism, not the correctness of the method.

The same operations as a library, with the same JSON-shaped answers and no
exceptions on invalid input:

```python
import brink.api as b
report = b.validate(model)               # model: dict, YAML text or a path
result = b.run(model)                    # {"status": ..., "results": {...}, ...}
check = b.verify(result, model)          # {"status": "reproduced" | "not_reproduced" | ...}
b.plot(model, result, "result.png")      # figure of the model and the result
```

Figures show the material regions with their
properties, the water table, weak layers, the search grid or block-search
objects, each method's critical surface with its factor of safety, the slices of the governing one, the status and
the input hash.

A result gives, for each method, the factor of safety **only if the solver
converged** (otherwise `null` with the status and a plain-language message),
the critical surface, the search statistics, the settings used, warnings
(e.g. a critical centre on the edge of the search grid), the brink version
and the SHA-256 of the input file. Exit codes: 0 all methods converged
(`verify`: reproduced), 1 invalid input, 2 some method did not converge,
3 internal error, 4 (`verify`) not reproduced or another model.

<details>
<summary><b>What the input format covers, version by version (0.2 to 0.6)</b></summary>

Format 0.2 covers SI units, a ground polyline, Mohr–Coulomb materials in
polygonal regions, a water table or r_u, soil nails and circular slip
surfaces (one circle or a grid search, optionally refined locally from
several starts) with Ordinary, Bishop, Janbu corrected, Spencer and GLE
(half-sine). An optional `reliability` section runs FORM on the limit state
F − 1 = 0: the critical surface is searched again at the design point and if
another surface fails there FORM is repeated on it and the lowest β governs;
Monte Carlo and importance sampling at the design point (an
independent check of FORM around beta = 3-5) are optional; since format 0.6
also on non-circular surfaces (a given polyline or a non-circular search,
run again at the design point with the same seed). Format 0.3 adds
non-circular slip surfaces (a given polyline, block search, path search or
particle swarm, each optionally optimised locally), weak layers, the
Anisotropic Linear strength model, a moment axis for Bishop and Ordinary
on non-circular surfaces, distributed surface loads (`loads`) and the Hu of
the water table (`water.hu`, a number or `auto`). Format 0.4 adds
pseudo-static seismic loading (`seismic: {kh: ...}`, horizontal) and names
the Hu option `parallel_seepage` (cos² of the water table's inclination;
`auto` is still read). Format 0.5 adds pore pressures from a steady
finite-element seepage analysis (`water.seepage`, with a `hydraulic`
conductivity per material; boundary conditions named by where they act:
fixed total head, seepage face, infiltration). It needs
[rift](https://github.com/soranz84/rift) (`pip install
git+https://github.com/soranz84/rift`), which solves it on a terrain-following
mesh; every result states how much the pore pressure changes on a mesh of
half the element size. Format 0.6 adds point loads (`loads` of type
`point`), the direction of sliding (`analysis.failure_direction`, instead
of the guess from the steepest ground segment) and tension cracks
(`tension_crack`: a depth or the line of the zone's bottom; dry, full or
partly filled), anchors (`supports` of type `anchor`: grouted or
end-anchored, active or passive), geotextiles (`supports` of type
`geotextile`) and piles (`supports` of type `pile`: shear, equivalent fluid
weight or Ito & Matsui), a vertical seismic coefficient (`seismic.kv`,
positive downward) and rapid drawdown on circles (`rapid_drawdown`: Army
Corps 2-stage, Duncan–Wright–Wong 3-stage, Lowe–Karafiath or B-bar, with
Bishop, Spencer and GLE) and a cohesion varying linearly with depth
(`cohesion_profile` in a material: below the top of its layer or below a
datum) and Sarma's method with non-vertical slices on a given polyline
(method `sarma`: bisecting, vertical, given or optimised boundary angles)
and transient seepage (`water.seepage.transient`: stages with their own
boundary conditions after the steady initial state, a `water_content` per
material; the stability analysis uses the pore pressures at the end of the
last stage) and probabilistic sampling (`reliability`: φ′ itself as a
variable, standard deviations, uniform and truncated distributions,
correlations between variables and Latin hypercube or random sampling with
the critical surface searched again for each sample; FORM can be switched
off).
Partial factors and the other features of the engine are not in the
format yet.
Examples: `brink/examples/acads_1a.yaml` (a benchmark),
`brink/examples/acads_1a_noncircular.yaml` (a path search),
`verification/models/vp009.yaml` (Slide2 Verification Problem #9 re-encoded:
block search, weak band, Auto Hu, two loads),
`verification/models/vp004.yaml` (Problem #4: three materials, kh = 0.15),
`brink/examples/nailed_slope.yaml` and `brink/examples/nail_design_case.yaml`
(soil nails and reliability), `brink/examples/seepage_slope.yaml` (steady
seepage, format 0.5) and `brink/examples/transient_seepage_slope.yaml`
(transient seepage, format 0.6), both illustrative models, not benchmarks.

</details>

### MCP server

`brink mcp` serves the same operations over the Model Context Protocol
(stdio), so an agent calls brink as tools: `brink_schema` (a short guide to
the input format, one feature at a time with `topic`), `brink_validate`,
`brink_plot_model` (PNG of the input), `brink_run` (result JSON and a PNG
of the result) and `brink_verify` (re-checks a result from its input;
never answered from the server's result cache). Analyses run as jobs: `brink_run` answers within
`wait_seconds` or returns a job id for `brink_job_result` and sends progress
notifications meanwhile, so a long reliability analysis never exceeds an agent
client's time limit. The server's instructions and the resource `brink://skill`
carry the reporting rules; `brink://examples/acads_1a` and
`brink://examples/acads_1a_noncircular` are example models.

```bash
uvx brink-slope --version                        # once: downloads brink
claude mcp add brink -- uvx brink-slope mcp      # Claude Code
```

The first command matters: the download can take more than a minute and an
agent may give up on a server that does not answer within 30 s. Later starts
take a few seconds.

Other MCP clients start the command `uvx brink-slope mcp`. With brink installed
by pip the command is `brink mcp` (or `python -m brink mcp`).

### Agent skill

`skills/brink/SKILL.md` teaches an LLM agent to use brink: collect the
inputs (never invent soil data), write and validate the model, run it, check
convergence and warnings and report the result with its status, settings,
input hash and limitations. Install it by copying `skills/brink` to
`~/.claude/skills/brink` (personal) or `.claude/skills/brink` (project).

numba is installed with brink on Windows and Linux (x86-64), Linux on ARM and
Macs with Apple silicon, for Python 3.10 to 3.15. Elsewhere (Intel Macs,
Windows on ARM) brink works without it but is much slower;
`pip install "brink-slope[fast]"` asks for it there too. With numba, the Morgenstern–Price slice march, the λ scan and
the λ root (Brent's method, ported from SciPy's BSD-licensed `brentq`) run as
compiled kernels; without it the pure-Python code runs. Both paths give
bit-identical factors of safety in the tests on Windows and Linux, Python
3.10 and 3.13 (`tests/test_kernels.py`; the port is checked against
`scipy.optimize.brentq` itself). The kernels' array sum follows NumPy's
pairwise order, but NumPy's own order depends on how it was built; on one
build a sum differed by one unit in the last place, so exact equality of
every intermediate sum is not guaranteed on every platform.

## Methods implemented

| Method | Status | Notes |
|---|---|---|
| Fellenius (ordinary method of slices) | implemented | diagnostic only |
| Bishop simplified | implemented, verified | fixed-point, tol 1e-12 |
| Spencer (Morgenstern–Price, constant λ) | implemented, verified | |
| GLE / Morgenstern–Price (half-sine λ) | implemented, verified | |
| Janbu simplified + corrected (f₀) | implemented, verified | d = arc-to-chord perpendicular, L = chord length |
| Sarma (1979), non-vertical slices (`sarma.py`) | implemented, verified on Slide's Sarma models; in the input format since 0.6 (given polyline) | #1–#7 on Slide's wedges within 0.025%, own angle optimisation within 0.09%; vertical slices (Sarma 1973, #8, #9) within 0.4%, not in the format |
| Tension crack (depth or polyline, dry or water-filled) | implemented, verified; in the input format since 0.6 | VP2 / #2, #56; GeoStudio SLOPE/W crack line dry and full −0.01% |
| Reinforcement (tieback, nail, geosynthetic, pile) | implemented; active/passive verified against the block closed form; nails (0.2), anchors, geotextiles and piles (0.6) in the input format | #54 pile 1.1932 vs 1.193 (force along the slip surface, as Slide's solved #049 shows); #106 Ito & Matsui within 0.62% |
| Planar wedge sweep / specified planes for reinforced walls | implemented | Janbu only; #47 0.8871 vs 0.890 (−0.3%); #48 0.8869 vs Slide 0.922 (−3.8%) but vs the original reference (Sheahan 2003) 0.887 |
| External point / distributed surface loads | implemented; in the input format since 0.3 (distributed) and 0.6 (point) | `loads.py`; Slide #47/#48; GeoStudio SLOPE/W surcharges, point loads, active/passive wedge within 0.1% |
| Water surfaces per material (water table, piezometric lines, Hu, Auto Hu = cos²α) | implemented, verified | Slide2 help, Water Parameters; #57 −0.3%, #27 +0.3% |
| Water-pressure grid (thin plate spline; TIN with local-TPS fallback) | implemented, verified | #10, #12, #13 pass; #12 Bishop 1.0664 vs 1.069, Spencer 1.0766 vs 1.079, GLE 1.0745 vs 1.077 (all −0.2%; slices in tension) |
| Finite-element seepage, steady (rift), from Slide's decks or brink's own input (format 0.5) | implemented; solver verified on Slide's meshes, own-format meshes checked | Groundwater manual: 14 of 18 comparable steady files on Slide's meshes; #002/#007 in format 0.5, mean head difference 6e-4 / 2.4e-3 of the range; #007 with strength added: F within 0.3% of Slide2 |
| Finite-element seepage, transient (rift.transient), on Slide's decks or brink's own input (format 0.6) | solver implemented and verified on Slide's meshes; own-format meshes checked against limits only | Terzaghi, Ferris and erfc analytical solutions; Groundwater manual #15–#21: 8 of 10 transient files pass at every stage end (#15, #16: 5 match Slide to 1e-4; #20, #21_1, #21_2 within 0.5%); format 0.6: unchanged boundaries keep the steady state, a long stage reaches the new one, F lies between the two steady states; no factor-of-safety benchmark |
| Power-curve strength τ = a(σn+d)^b + c | implemented, verified | iteration on base normal stress; #44/#45/#61 power-curve files within 0.2% |
| Non-circular surfaces: Spencer/GLE (any moment point), block search, path search, Monte-Carlo optimisation | implemented, verified on Slide's solved models | #7, #9, #18, #19, #46, #63 pass; Bishop only with a model axis |
| Composite surfaces (circle conforming to the lower boundary) | implemented, verified | general moment equilibrium about the circle centre; #22, #33 pass, #57 +0.27% |
| Pseudo-static seismic (k_h) | implemented, verified | VP4: 1.0156/0.9911/0.9867 vs 1.016/0.991/0.989 |
| Non-circular surfaces (specified polyline) | implemented, validated | all methods (Bishop and Ordinary about an axis); see below |
| Undrained strength increasing with depth (below the layer top or below a datum) | implemented, verified; in the input format since 0.6 (`cohesion_profile`; #23, #31, #73, #83, #84 converted equal the batch) | #23 1.1944 vs 1.192; #84 cz-5/10/15; #83 profile I; φ = 0 quadrature test |
| Rapid drawdown: Army Corps 2-stage, Duncan–Wright–Wong 3-stage, Lowe–Karafiath (`drawdown.py`) | implemented, verified on Slide's solved models; in the input format since 0.6 (circles; Bishop, Spencer, GLE; #95–#101 converted equal the batch) | #95, #96, #97, #98 pass; on Slide's circles −0.25…−0.0%; #99_3 (Corps #2 under ponded water) 1.5407 vs 1.534 (+0.44%); a Corps #1 angle given in the model (`corpeng_val`) is used; B-bar (#101 pass, #100 −0.7%) |
| Force-equilibrium methods Corps of Engineers #1/#2, Lowe–Karafiath | implemented (drawdown models); shear strength floored at zero, τ = max(0, c′ + σ′ tan φ′), as for Bishop, Janbu and Ordinary | #99_1/#99_2 inclinations equal Slide's; #51 Corps #2 1.4244 vs 1.422 (without the floor 1.3988), Lowe–Karafiath 1.2897 vs 1.288; of the other 28 force-method files only #59 (Lowe–Karafiath +0.3%, no published value) and #99_2 (+0.03%) change |
| Saturated unit weight below the water table | implemented, verified | Slide2 help, Unit Weight; #27 1.3960 vs 1.396 |
| Discrete strength functions, SHANSEP, Hoek–Brown | **not implemented** | models using them are refused |
| Ponded water / reservoir load on the slope | implemented, verified | equals buoyant-weight analysis (Bishop/Janbu 1e-4, Spencer/GLE 0.2%) |
| Mirror symmetry of horizontal forces | verified | seismic, point load, ponded water; all methods |
| Infinite-strength (slip-surface exclusion) zones | implemented | surfaces through them are not candidates |
| Search focus (point / tangent line) | implemented | #028 Example 1: 1.1275 vs 1.128 |
| Probabilistic sampling (Latin hypercube or random; uniform, truncated normal/lognormal, correlated c–φ; critical surface searched again per sample), format 0.6 | implemented; checked on Rocscience's Response Surface Examples 1 and 5 | 1000 samples, Bishop, circles: P_f 9.4% / 22.8% / 19.6% vs Slide's 100-sample 9% / 25% / 21% (inside their 95% intervals); mean F within two standard errors. Examples 2, 3, 4 and 6: no model published (`verification/response_surface.py`) |
| Probabilistic sampling and Taylor series against the literature (`verification/probabilistic_literature.py`) | checked on four Chowdhury & Xu (1995) surfaces and the Li & Lumb slope (Hassan & Wolff 1999) | 10000 samples, Bishop, fixed surfaces: P_f of all four within ±2 points of the paper (example 1 rebuilt from Ireland 1954: 1a 26.5% vs 26.6%, 1b 27.9% vs 27.4%); Li & Lumb β 2.330 vs 2.336 (±0.03) |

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
workflow (artifact `verification-reports`) or from the assets of a release,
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

<details>
<summary><b>How the campaign treats searches, solvers, supports, water and the failure direction</b></summary>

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
records every method's status and the per-circle status counts of the search,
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

</details>

## Non-circular slip surfaces

`brink.geometry.PolylineSurface` is a general slip surface: slices are cut
vertically and each base is the chord between the surface's two points at the
slice edges, exactly as for a circle, so the slice machinery is shared.

Validated by two anchors that need no other software:

* **Closed form for a plane.** On a straight surface every method reduces to
  `F = [cL + W cos(alpha) tan(phi)] / [W sin(alpha)]`.  Bishop, Fellenius and
  Janbu (f0 = 1 for a plane) all return the analytic value to 1e-9 at 5, 10, 40,
  200 and 300 slices.
* **A circle described as a polyline.** Sampling the verified ACADS 1(a) circle
  and analysing it as non-circular returns the circular results to 1.4e-8.

Since 29 Nov 2026 **Spencer and GLE** solve a general surface with the
moment equation about any point (base-force moment arms of the general
formulation) and **Bishop and Ordinary** take moments about an axis point
(the model's axis, else the chord-midpoint rule observed in Slide's output;
see the overview report).  Until then only Janbu was available on a general
surface.

Non-circular searches (`brink/ncsearch.py`, used by the verification batch on
Slide's model files and, since input format 0.3, by brink's own input): block search (including multiple block
groups and downward projections), path search, a particle swarm
(`brink/pso.py`, free vertex spacing), Monte-Carlo surface optimisation with
vertex refinement and a BOBYQA polish (`brink/bobyqa.py`, brink's own
implementation of Powell 2009).  Weak layers (`brink/weaklayer.py`) and the
Anisotropic Linear strength model are supported in these searches. In
brink's own input the local optimisation runs one process per method
(`BRINK_WORKERS` caps the number); the methods are independent, so the result
does not depend on it.

## Citing brink

Use the metadata in [`CITATION.cff`](https://github.com/soranz84/brink/blob/main/CITATION.cff) (GitHub: "Cite this
repository"). Every release is archived on Zenodo:
[10.5281/zenodo.24822380](https://doi.org/10.5281/zenodo.24822380) (all
versions); version 0.4.2 is
[10.5281/zenodo.25864679](https://doi.org/10.5281/zenodo.25864679),
version 0.4.1 [10.5281/zenodo.25832799](https://doi.org/10.5281/zenodo.25832799),
version 0.4.0 [10.5281/zenodo.25814930](https://doi.org/10.5281/zenodo.25814930),
version 0.3.0 [10.5281/zenodo.25136335](https://doi.org/10.5281/zenodo.25136335),
version 0.2.0 [10.5281/zenodo.25115416](https://doi.org/10.5281/zenodo.25115416),
version 0.1.0 [10.5281/zenodo.24822381](https://doi.org/10.5281/zenodo.24822381).

## Funding

Funded by the European Union under the Marie Skłodowska-Curie Actions Staff Exchanges project 101182689 Geotechnical Resilience through Intelligent Design (GRID). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.
Project site: <https://grid.boku.ac.at>.

## Contributing

See [`CONTRIBUTING.md`](https://github.com/soranz84/brink/blob/main/CONTRIBUTING.md) and the
[code of conduct](https://github.com/soranz84/brink/blob/main/CODE_OF_CONDUCT.md).

## Provenance and licensing

The numerical engine is derived from the author's research codebase for
limit-equilibrium slope stability (the `slip` project, same authorship),
cleaned up, reviewed and re-verified for this project. It is released under
the MIT license. Verification targets values *published* in the Rocscience
Slide2 Slope Stability Verification Manual (© Rocscience Inc., 2022); the manual itself is
not redistributed here. Numerical methods are from the primary literature
(Fellenius 1936; Bishop 1955; Morgenstern & Price 1965; Spencer 1967), see the
report's bibliography. brink is an independent implementation and is not
affiliated with Rocscience Inc. or with the ACADS survey authors.
