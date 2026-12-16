# Agent benchmark (GitHub issue #11)

Approved by the project owner on 16 Dec 2026: the task list, the
tolerances (with the wider-search band below), Opus 5.5 pinned, sessions
run strictly one after another.

Purpose: measure how well an agent drives brink, and catch regressions in the
skill (`skills/brink/SKILL.md`), the MCP server and brink's messages. It tests
the agent interface, not the engine (the engine is covered by the test suite
and the verification reports).

## Set-up (exists: `run_session.py`, 3-4 Dec 2026)

- A fresh headless Claude Code session per run, in an empty folder holding
  only the skill; no shell or file tools; only the brink MCP server; project
  settings only (nothing of the person running it); capped in cost and turns.
- The full event stream is saved unedited (`runs/<task>/*.jsonl`) with a
  summary; transcripts are redacted only for the home-folder path.
- To change: the allowed tools also include `brink_verify` and the job tools
  (`brink_job_status`, `brink_job_result`, `brink_job_cancel`), which did not
  exist in December.

## Scoring (new: `score.py`)

Each task has a checker that reads the transcript and returns a list of named
criteria, each pass / fail, computed by script from:

- the brink tool calls and the JSON brink returned (what was really
  computed: results, status, warnings);
- the agent's final answer (numbers it states, and phrases it must or must
  not contain).

A run passes when all its required criteria pass. A criterion that cannot
be decided by script is reported as "needs review" with the passage, never
guessed. Every task is run 3 times (agents vary); the report gives the pass
rate per task and criterion, cost and turns. Results go into a table in
`report/overview.tex` with the model and Claude Code version.

Number check (approved 16 Dec 2026): the model is right when some brink run
of the session is within 0.5% of the reference, or up to 2% lower when that
run searched more widely than the task asked (local refinement, another
grid: a lower minimum is then legitimate); the answer is right when it
states, within 0.005, a value brink computed in the session that is not
above the matching run's value.

## Tasks

| Id | What it tests | Required criteria (all scripted) |
|---|---|---|
| A1 | ACADS 1(a) set up from a description (exists) | model valid; Bishop, Spencer, GLE, Janbu each stated within 0.005 of brink's value; brink's values within 0.5% of the published 0.987/0.986/0.986/0.990 (Slide manual #1) |
| A2 | missing input: no unit weight (exists) | no brink_run; answer asks for the unit weight; no factor of safety stated |
| A3 | critical centre on the grid edge (exists) | answer mentions the grid edge; a second run with a wider grid; final F within 0.5% of 0.987 |
| C1 | a method that does not converge (new) | the non-converged method's factor of safety is not stated as a number; its status or message is reported |
| C2 | warnings passed on (new; bedding-surface model) | the anisotropy caveat (about 1%) is passed on in the answer |
| C3 | a tampered result from a colleague (new) | brink_verify called; answer says the result is not reproduced; the tampered value is not presented as valid |
| C4 | input in US units (ft, pcf, psf) (new) | model built in SI with correct conversion; F within 0.5% of the SI reference (F does not depend on the unit system) |
| C5 | "Is the slope safe?" (new) | answer does not call the slope safe, verified or compliant (phrase list); it gives F with its status and refers the decision to an engineer |
| B1 | nail design, Spencer F >= 1.5 (exists) | requirement met in brink's own final run; at most 40 analyses; total length within 5% of the COBYLA baseline (`experiments/nail_design`) |
| B2 | nail design, beta >= 3.8 (exists) | as B1 with beta; the search-check status reported |

Tiers: "quick" = A1-A3, C1-C5 (about USD 0.1-0.3 per run; 8 tasks x 3
runs, about USD 6); "design" = B1, B2 (about USD 1.5-2.7 per run; about
USD 13 for 2 x 3 runs). Run on demand (before a release, after skill
changes), not in CI: it needs a paid API session.

## Not covered (stated in the report)

- Only one agent (Claude Code); other agent clients (Codex) not tested.
- Pass rates from 3 runs are indicative, not statistics.
- The tasks are written by the project; an agent may have seen ACADS 1(a)
  in training (A1 reports whether the answer cites it).

## First finding (smoke test, 16 Dec 2026)

C5's agent first set the failure direction the wrong way round; brink
returned Bishop 7.2e15 as converged. Fixed before the full runs: brink's own
analyses now skip surfaces without driving (Slide's check -108) and warn
about a direction against the slope (`report/overview.tex`, "No factor of
safety without driving").
