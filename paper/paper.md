---
title: 'brink: a verified limit-equilibrium slope-stability engine designed to be driven by software agents'
tags:
  - Python
  - geotechnical engineering
  - slope stability
  - limit equilibrium
  - method of slices
  - agents
authors:
  - name: Enrico Soranzo
    orcid: 0000-0001-5594-4509
    affiliation: 1
affiliations:
  - name: Institute of Geotechnical Engineering, BOKU University, Vienna, Austria
    index: 1
date: 3 December 2026
bibliography: paper.bib
---

<!-- DRAFT (3 December 2026). Numbers are those of the repository on that date
(report/overview.tex, report/progress-2026-12-03c.tex) and must be updated
before submission. -->

# Summary

Whether a natural slope, a cut or an embankment can slide is one of the most
frequent questions in geotechnical engineering. It is usually answered with
the limit-equilibrium method of slices: a trial slip surface is drawn through
the ground, the sliding mass above it is divided into vertical slices, and a
factor of safety is computed from the equilibrium of the slices; a search over
many trial surfaces finds the critical one. `brink` is an open-source Python
engine for this analysis in two dimensions. It implements the Ordinary
(Fellenius), Bishop simplified [@Bishop1955], Janbu simplified and corrected
[@Janbu1973], Spencer [@Spencer1967] and Morgenstern–Price/GLE
[@MorgensternPrice1965; @FredlundKrahn1977] methods, the force-equilibrium
methods used in rapid-drawdown analyses (Corps of Engineers 1 and 2,
Lowe–Karafiath), and circular and non-circular searches. Every result carries
the solver status, warnings, the settings used, the software version and a
hash of the input. `brink` is designed to be driven by large-language-model
agents as well as by people: it has a documented input format with a JSON
Schema, a command line and a library interface that answer in JSON, figures of
the model and of the result, a Model Context Protocol server [@MCP], and an
agent skill that instructs an agent how to report results honestly.

# Statement of need

Slope-stability analyses support decisions on the safety of people and
infrastructure, and the factors of safety they produce are often close to the
threshold that separates an acceptable from an unacceptable design. The
programs used in practice are mostly commercial and closed; their formulations
of the methods, the details of their surface searches and their handling of
edge cases are only partly documented. Researchers who need a scriptable,
inspectable engine, for example to couple limit equilibrium with optimisation
or machine-learning methods for locating critical surfaces [@Soranzo2022],
have few open alternatives whose results are checked against an established
benchmark set.

A second need is new. Engineers increasingly work through software agents
that write inputs, run programs and summarise results. A slope-stability
engine used in this way must not let an agent report a number that the solver
did not actually produce: non-convergence, inadmissible roots and unverified
features have to be explicit in a form the agent reads. `brink` therefore
never returns a bare factor of safety. A value is reported only if the solver
converged and the solution passed its admissibility checks; otherwise the
result states why there is none, in a stable status code and in plain
language. Validation of the input lists every problem with its location and a
suggested fix, so that an agent can correct a model without guessing.

# State of the field

Open-source limit-equilibrium codes exist in Python. pySlope [@pySlope]
analyses circular surfaces with Bishop's method; pyCSS [@pyCSS] implements the
Fellenius and Bishop methods on circular surfaces; xslope [@xslope] offers
several methods of slices together with seepage and strength-reduction
analysis. `brink` differs in three respects that motivated a new code rather
than a contribution to an existing one: (i) its development is organised
around a systematic, problem-by-problem comparison with a published
verification set, including non-circular surfaces, reinforcement, pore
pressures and rapid drawdown; (ii) its solvers report a status and enforce
admissibility checks on every root, such as the $m_\alpha$ limit of
@WhitmanBailey1967 [see also @DuncanWright2014] and its extension to the interslice inclination, rather
than returning the first number found; and (iii) its interface is designed for
agents. Commercial programs remain the reference in practice; `brink` uses the
Rocscience Slide2 verification manual [@RocscienceVerification], which collects
published benchmark problems such as the ACADS set [@GiamDonald1989], only as
an independent reference.

# Software design

The numerical engine (`brink.lem`, `brink.geometry`) is independent of any
input format, interface or plotting. Slices are built from a ground polyline,
polygonal material regions and a slip surface, which may be a circle, a
polyline or a composite surface. The force methods march through the slices
and solve for the interslice force function scaling $\lambda$ and the factor
of safety with bracketed root finding; every root is re-evaluated and checked
for moment closure, for the base-normal denominator, and for tension at the
slice bases, which is reported as a warning. Searches comprise centre grids,
an implementation of the documented Auto Refine and Slope Search strategies,
block and path searches for non-circular surfaces, and Monte-Carlo surface
optimisation [@Greco1996]. Random searches use fixed seeds and independent
streams per method, so results are reproducible.

The interface layers sit on top of this engine. A model is a YAML file
validated against a JSON Schema in two stages (schema, then checks the schema
cannot express, such as region coverage of the soil body). The command line
(`brink validate`, `run`, `plot`, `schema`), the library (`brink.api`) and the
MCP server expose the same operations and return the same JSON structures.
Figures show the regions with their properties, water, the search grid and
each method's critical surface (\autoref{fig:acads}). An importer for Slide2
model files is used for interoperability and verification only; it is not
`brink`'s native format.

![Result figure written by `brink run --figure` for the ACADS 1(a) slope: the critical circle of each method with its factor of safety, the slices of the governing surface, the run status and the input hash.\label{fig:acads}](figs/cli_acads_result.png){width="90%"}

Trade-offs were made in favour of traceability. Behaviour that the reference
documentation does not specify is implemented only after a decision recorded
in the repository, behind a named switch, with the evidence that motivated it
and an open question to the reference's vendor. Input format 0.1 exposes only
circular surfaces; non-circular surfaces, loads and reinforcement are available
in the engine but not yet in the format, and the format refuses rather than
approximates them.

# Verification

Verification is designed alongside the implementation. The repository contains
a LaTeX report per iteration and a per-problem ledger generated from the
results. Against the 111-problem Slide2 verification manual, the 102 problems
with a model file are analysed; with the acceptance criterion
$|\Delta F| \le \max(0.005,\ 0.005\,F_\text{pub})$ on one primary model file
per problem, 214 of 256 method-level comparisons pass and 95 problems pass on
their headline method. On the non-circular variants, 48 of 116 comparisons
pass. Where `brink` is evaluated on exactly the surfaces of solved reference
models, the median difference is typically within 0.1 %, which separates
differences in the equations from differences in the search. Remaining
differences are explained in the reports, among them undocumented search
details and spurious Morgenstern–Price roots on strongly concave optimised
surfaces, which are under investigation and are not counted as verified. The
test suite (337 tests) includes regression tests against published values,
mirror tests and an end-to-end test of the command line on ACADS 1(a), which
reproduces the published Bishop, Spencer, GLE and Janbu values within 0.06 %.

# Research impact statement

`brink` is developed to serve as the limit-equilibrium component of research
on the automatic location of critical slip surfaces, continuing work on
reinforcement-learning search [@Soranzo2022], and of a companion project that
builds on its interface. <!-- TODO: replace with concrete, citable uses
(publications, preprints, courses, other groups) before submission; JOSS does
not accept aspirational statements. -->

# AI usage disclosure

<!-- TODO: complete and confirm. -->
Large parts of the code, tests, verification scripts, reports and of this
paper's first draft were written with the assistance of Claude (Anthropic;
Claude Code, model Claude Opus 5.5), working under the author's direction.
The author defined the scope and the verification strategy, made the decisions
on every method variant and on every rule adopted from reference results, and
reviewed, edited and validated the AI-assisted outputs.

# Acknowledgements

Funded by the European Union under the Marie Skłodowska-Curie Actions Staff Exchanges project 101182689 Geotechnical Resilience through Intelligent Design (GRID). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.

`brink` is a developing engineering tool. It does not replace qualified
engineering judgement or independent review.

# References
