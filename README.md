<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/soranz84/brink/main/docs/logo/brink-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/logo/brink-logo.svg" alt="brink: limit-equilibrium slope stability" width="480">
  </picture>
</p>

<!-- mcp-name: io.github.soranz84/brink -->


<h3 align="center">Ask an AI agent if a slope is stable. Get an analysis you can check.</h3>

<p align="center">
  <a href="https://pypi.org/project/brink-slope/"><img src="https://img.shields.io/pypi/v/brink-slope?color=257de0&label=PyPI" alt="PyPI version"></a>
  <a href="https://github.com/soranz84/brink/actions/workflows/tests.yml"><img src="https://github.com/soranz84/brink/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://github.com/soranz84/brink/blob/main/docs/verification.md"><img src="https://img.shields.io/badge/verification-229%20of%20273%20within%200.5%25-00b894" alt="verification: 229 of 273 within 0.5%"></a>
  <a href="https://doi.org/10.5281/zenodo.24822380"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.24822380.svg" alt="DOI"></a>
  <a href="https://github.com/soranz84/brink/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT license"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/brink-demo.gif" alt="A Claude Code session: the user describes a 10 m slope in two soils, brink checks and draws the model, finds the critical circle and returns a factor of safety of 1.35 with Bishop and Spencer; Claude explains the result and its limits" width="100%">
</p>

<p align="center"><b><a href="https://soranz84.github.io/brink/">Website</a></b>: try to find the critical slip circle yourself and open finished analyses</p>

brink is an open-source engine for limit-equilibrium slope stability. You
describe the slope in plain language and your agent writes the model. brink
checks it, draws it, searches for the critical slip surface and returns the
factor of safety with its status, warnings and settings. The number comes from
brink, not from the language model.

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). In a terminal:

```bash
uvx brink-slope --version                                   # once: downloads brink, a minute or two
claude plugin install brink --marketplace soranz84/brink    # adds it to Claude Code
```

Then ask, for example:

> Is a 10 m high slope at 1V:2H stable? Silty clay, c′ = 8 kPa, φ′ = 23°,
> 20 kN/m³, no groundwater. Use brink and show me the critical slip surface.

Do not skip the first command: an agent may give up on a server that is still
downloading. The plugin contains the brink tools and a skill that teaches Claude
to use them and to report honestly.

**Other agents** that support MCP start brink with `uvx brink-slope mcp`. Agents
that read web pages can start from [`llms.txt`](https://raw.githubusercontent.com/soranz84/brink/main/llms.txt).

<details>
<summary><b>Without an agent: command line and Python</b></summary>

```bash
pip install brink-slope
brink schema basic                               # short guide to the input format, with an example
brink run model.yaml -o result.json --figure result.png
```

```python
import brink.api as b
result = b.run("model.yaml")                     # the same answer as a dict
b.plot("model.yaml", result, "result.png")
```

More in [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md).

</details>

## Why you can check it

- **No bare numbers.** A factor of safety is given only if the solver converged.
  Otherwise the result says why there is none.
- **You see the model first.** brink draws the geometry, soils and water before
  the analysis, so a misunderstanding shows up early.
- **Anyone can repeat it.** Every result carries the brink version, its settings
  and a fingerprint of the input. `brink verify` runs it again and compares.
- **Tested against published values.** brink reproduces 229 of the 273 factors
  of safety it is compared with in the Slide2 verification manual within 0.5% or
  0.005. The other 44 are listed too.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_verification_dark.png">
    <img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_verification.png" alt="229 of 273 published factors of safety of the Slide2 verification manual reproduced within 0.5% or 0.005; most of the rest within a few per cent" width="92%">
  </picture>
</p>

[How brink is verified](https://github.com/soranz84/brink/blob/main/docs/verification.md) · [full report (PDF, in the release files)](https://github.com/soranz84/brink/releases/latest)

> **Status.** brink is under development and verification. It is not certified for design
> and does not replace a qualified engineer's judgement.

## What it can do

| Area | Included |
|---|---|
| **Methods** | Ordinary, Bishop, Janbu, Spencer, GLE/Morgenstern–Price, Sarma |
| **Slip surfaces** | circles by grid search; non-circular by block search, path search or particle swarm, with local optimisation |
| **Soil** | Mohr–Coulomb, undrained strength changing with depth, anisotropic strength, weak layers |
| **Water** | water table, r<sub>u</sub>, tension cracks, rapid drawdown, finite-element seepage (with [rift](https://github.com/soranz84/rift)) |
| **Loads** | surcharges, point loads, pseudo-static seismic loading |
| **Support** | soil nails, anchors, geotextiles, piles |
| **Reliability** | FORM, Monte Carlo, importance and Latin hypercube sampling |

Not available: Hoek–Brown, SHANSEP and discrete strength functions. Not every
combination of features is possible; brink says so when it refuses a model.
Details in [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md).

<table>
<tr>
<td width="50%"><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/verification_058_tieback_wall.png" alt="brink: critical circle of a retaining wall with eight materials, a water table and grouted tiebacks"></td>
<td width="50%"><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/verification_091_geotextile_wall.png" alt="brink: critical circle of a stepped wall reinforced with geotextiles"></td>
</tr>
<tr>
<td><b>Retaining wall with tiebacks</b>, eight materials and a water table. Bishop 1.149, published 1.147 (Slide2 problem 58).</td>
<td><b>Wall reinforced with geotextiles.</b> Bishop 0.983, published 0.985 (Slide2 problem 91).</td>
</tr>
<tr>
<td><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_noncircular.png" alt="brink result: optimised non-circular path search on the ACADS 1(a) slope"></td>
<td><img src="https://raw.githubusercontent.com/soranz84/brink/main/docs/img/readme_nails.png" alt="brink result: slope with four rows of passive soil nails and the critical circle"></td>
</tr>
<tr>
<td><b>Non-circular search</b> on the ACADS 1(a) benchmark slope.</td>
<td><b>Soil nails</b> with the critical circle.</td>
</tr>
</table>

## Documentation

| Page | Content |
|---|---|
| [Using brink](https://github.com/soranz84/brink/blob/main/docs/usage.md) | command line, Python, input format, MCP tools, agent skill |
| [Methods](https://github.com/soranz84/brink/blob/main/docs/methods.md) | every method with its status and checks |
| [Verification](https://github.com/soranz84/brink/blob/main/docs/verification.md) | results, rules and known differences |
| [Development](https://github.com/soranz84/brink/blob/main/docs/development.md) | set-up, repository layout, tests |
| [Changelog](https://github.com/soranz84/brink/blob/main/CHANGELOG.md) | what changed in each version |

Found a problem or a slope brink gets wrong? [Open an issue](https://github.com/soranz84/brink/issues).

## Citing brink

Use the metadata in [`CITATION.cff`](https://github.com/soranz84/brink/blob/main/CITATION.cff) (GitHub: "Cite this
repository"). Every release is archived on Zenodo:
[10.5281/zenodo.24822380](https://doi.org/10.5281/zenodo.24822380) (all
versions); version 0.4.4 is
[10.5281/zenodo.25875931](https://doi.org/10.5281/zenodo.25875931),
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
