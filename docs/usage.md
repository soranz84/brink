# Using brink

[README](https://github.com/soranz84/brink/blob/main/README.md) · [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md) · [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md) · [Verification](https://github.com/soranz84/brink/blob/main/docs/verification.md) · [Development](https://github.com/soranz84/brink/blob/main/docs/development.md)

How to install brink is in the README.

## Command line (input format 0.6)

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

## Report

Not in version 0.4.3: it comes with the next release and is on `main` until then.

`brink run model.yaml --report report.html` writes the analysis as one HTML file.
It opens in any browser without a network connection or an installation, so it can
be sent to someone who does not have brink. The reader can zoom the cross-section,
switch between the methods and point at a soil, slice or support for its values.
All warnings, tables and settings are on the page. The model and the result are
inside the file and can be saved to check them with `brink verify`. In Python:
`b.report(model, result, "report.html")`; for agents: `brink_report`.

The report contains the complete model. Folder names of your computer are left
out, apart from what the model itself contains.

## MCP server

`brink mcp` serves the same operations over the Model Context Protocol
(stdio), so an agent calls brink as tools: `brink_schema` (a short guide to
the input format, one feature at a time with `topic`), `brink_validate`,
`brink_plot_model` (PNG of the input), `brink_run` (result JSON and a PNG
of the result) and `brink_verify` (re-checks a result from its input;
never answered from the server's result cache). Analyses run as jobs: `brink_run` answers within
`wait_seconds` or returns a job id for `brink_job_result` and sends progress
notifications meanwhile, so a long reliability analysis never exceeds an agent
client's time limit. The server's instructions and the resource `brink://skill`
with its pages (`brink://skill/results`, `brink://skill/supports`, ...) carry the
reporting rules; `brink://examples/acads_1a` and
`brink://examples/acads_1a_noncircular` are example models.

In Claude Code the plugin (next section) adds the server. To add the server without
the skill: `claude mcp add brink -- uvx brink-slope mcp`. Use only one
of the two; otherwise the tools appear twice. Other MCP clients start the command `uvx brink-slope mcp`. With brink installed
by pip the command is `brink mcp` (or `python -m brink mcp`).

## Claude Code plugin

```bash
claude plugin install brink --marketplace soranz84/brink     # Claude Code 2.1.292 or later
claude plugin update brink@brink                              # after a new release
```

With an older version run `claude plugin marketplace add soranz84/brink`, then
`claude plugin install brink@brink`. The plugin contains the MCP server and the
skill. It starts the brink version it was released with, so both always fit
together. It needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

If the tools do not appear, uv is missing or the first download was too slow for
Claude Code. Run `uvx brink-slope --version` once; if that works, reconnect with
`/mcp`. Claude Code remembers a server that failed and may not try it again by
itself for a while, also in a new session.

## Agent skill

`skills/brink/SKILL.md` teaches an LLM agent to use brink: collect the
inputs (never invent soil data), write and validate the model, run it, check
convergence and warnings and report the result with its status, settings,
input hash and limitations. The core page is short; `references/` has a page for
each special feature, read only when needed. The plugin installs the skill. For
other agents copy the whole folder `skills/brink`, in Claude Code to
`~/.claude/skills/brink` (personal) or `.claude/skills/brink` (project).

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

## Compiled kernels (numba)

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
