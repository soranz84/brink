---
name: brink
description: Run two-dimensional limit-equilibrium slope-stability analyses with brink (factor of safety by Ordinary, Bishop, Janbu corrected, Spencer, GLE; circular slip surfaces by one circle or a grid search, non-circular ones by a given polyline, block search, path search or particle swarm; weak layers; anisotropic strength). Use when the user asks for a slope stability check, a factor of safety of a slope, embankment or cut or wants to set up, validate, run or explain a brink model (YAML). Covers writing the input, reading the JSON result and reporting non-convergence, warnings and unverified features honestly.
---

# brink: slope stability for agents

brink is an open-source limit-equilibrium engine. You write a model, brink
checks it, draws it, analyses it and answers in JSON. You explain the result to
the user.

brink is a developing engineering tool under verification. It does not replace
qualified engineering judgement or independent review. Say this whenever you
give a factor of safety that may be used for a decision.

## Workflow

| Step | MCP tool | Command line |
|---|---|---|
| input format | `brink_schema`, with `topic` for one feature | `brink schema basic`, `brink schema TOPIC` |
| check the model | `brink_validate` | `brink validate model.yaml` |
| draw the model | `brink_plot_model` | `brink plot model.yaml -o model.png` |
| analyse | `brink_run` | `brink run model.yaml -o result.json --figure result.png` |
| report to open or send on (after version 0.4.3) | `brink_report`, with the full path of an `.html` file | `brink run model.yaml --report report.html` |
| re-check a result | `brink_verify` | `brink verify result.json model.yaml` |

1. **Collect the inputs from the user.** Never invent soil data, water levels,
   loads, support capacities or geometry. If a value is missing (unit weight,
   cohesion, friction angle, water level, geometry), ask. If the user wants an
   assumption, state it in your answer.
2. **Write the model** from the short guide and its example. Units are m, kPa,
   kN/m3 and degrees; convert others and say so.
3. **Validate.** On `"status": "invalid_input"` fix every listed issue (`path`
   says where, `hint` how) and validate again. Do not run an invalid model; do
   not weaken the input to pass validation.
4. **Show the input figure** to the user, so they can confirm the geometry,
   materials and water before the analysis.
5. **Run.** A long analysis comes back as `{"status": "running", "job_id": ...}`:
   call `brink_job_result` with that id and the same model until it is done. Do
   not resubmit an identical model. Do not work around a slow analysis by
   computing on fixed surfaces yourself: that skips brink's search checks.
6. **Check, then report** (below).

**The brink tools are missing?** The first start downloads brink, which can take
longer than the agent waits. With a shell, run `uvx brink-slope --version` once
(a minute or two; it needs [uv](https://docs.astral.sh/uv/)), then ask the user
to reconnect the server (`/mcp` in Claude Code; a new session alone may not retry). Or work on the command line:
every `brink ...` command also runs as `uvx brink-slope ...`. With neither tools nor
a shell, give the user the model and the commands, not a factor of safety.

## Checks before you report a number

- **Only brink's numbers.** Never state a factor of safety that brink did not
  compute in this session: no hand estimate (not even marked as one) and no value
  you remember for a similar slope. Nobody could check or repeat it.
- **Only converged values.** Report a factor of safety only if that method has
  `"converged": true`. If `factor_of_safety` is `null`, give its `status` and
  `message` in plain words; never substitute another method's number or a guess.
- **Pass on every warning**, those in `warnings` and those of each method
  (`results.<method>.warnings`), in its own wording ("may be" and "is
  probably" differ).
- **Critical centre on the edge of the search grid:** the minimum may lie
  outside. Extend the grid on that side and run again before reporting.
- **Compare the methods.** Bishop, Spencer and GLE usually agree within a few
  per cent on circles. Mention and investigate a large spread.
- **Do not present a Spencer or GLE value as reliable on its own** when it
  carries a warning about the line of thrust, interslice shear far above the
  boundary strength, curves F(lambda) that cross several times or Spencer and
  GLE far apart: it may be a false solution. Compare with Bishop and Janbu and
  tell the user.
- **Look at the critical surface.** A tiny surface at the toe or one that reaches
  the model edge may not be the mechanism the user cares about.
- **For design or a comparison with a target** set `refine: true`; the grid alone
  can miss the minimum by several per cent. If the value is close to the target,
  check once more with a finer grid.
- **A non-circular search is random:** a low value found, not a proven minimum.
  For a design check run it again with another `seed`.

Any other status or warning, or a value that looks odd: read
[references/results.md](references/results.md).

## Reporting

Show the result figure and the tables brink returns (`--tables out.md` on the
command line) rather than retyping numbers. If your brink has
the HTML report (versions after 0.4.3), offer it when the user wants to keep the
analysis or send it on. Give, at minimum:

- each method's factor of safety (3 decimals) or why there is none;
- the critical surface (centre, radius, where it meets the ground);
- the search used (grid ranges, intervals, radii, number of surfaces analysed)
  and the number of slices;
- every warning;
- the input hash (`input.sha256`) and `brink_version`;
- the disclaimer above.

Do not call a result "verified", "safe" or "compliant". Whether a factor of
safety is enough is for the user or their engineer to judge against their code or
standard. Do not describe a feature as verified unless the case is listed as
verified in the repository's `report/overview.pdf`.

**A result you did not compute in this session** (a colleague's `result.json`):
use `brink_verify`. `reproduced` means brink computes the same numbers from that
input, not that they are right or the slope is safe. On `not_reproduced` say
which entries differ and do not use the recorded values; on `input_mismatch` the
model is not the one the result came from.

## Special features: read the page first

Each page says what to ask the user, what the numbers mean and how far the
feature is checked. The keys are in `brink_schema` with the topic.

| The slope has | Read | Topics |
|---|---|---|
| overlapping soil regions, a vertical face, ponded water; Python instead of the command line | [references/format.md](references/format.md) | `basic`, `water` |
| a non-circular surface, a weak layer, anisotropic strength | [references/noncircular.md](references/noncircular.md) | `noncircular`, `weak_layers`, `materials` |
| loads, an earthquake, a tension crack, strength increasing with depth, no clear failure direction | [references/loads.md](references/loads.md) | `loads`, `seismic`, `tension_crack`, `materials`, `analysis` |
| nails, anchors, geotextiles, piles | [references/supports.md](references/supports.md) | `supports` |
| rapid drawdown, seepage by finite elements | [references/water.md](references/water.md) | `rapid_drawdown`, `seepage` |
| uncertain parameters, a probability of failure | [references/reliability.md](references/reliability.md) | `reliability` |
| given wedges with inclined boundaries (Sarma) | [references/sarma.md](references/sarma.md) | `analysis` |

Without access to these files read the MCP resources `brink://skill/results`,
`brink://skill/noncircular` and so on.

For supports and loads always ask if the values are characteristic or design
(factored) and say which in the report: brink has no partial factors.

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
