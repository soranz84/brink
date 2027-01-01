# brink strategy

30 December 2026. Working document: update it when a step is finished or a
decision changes.

## Goal

brink is the first stop for an agent that needs a limit-equilibrium slope
stability calculation: easy to find, installed with one command, quick to
answer and honest about what it computed. Work on the engine continues at the
same time.

## Where brink stands

| Area | State on 30 December 2026 | Assessment |
|---|---|---|
| Being found | Not on PyPI. A search of the official MCP registry does not find it. No plugin, `llms.txt` or website. | Weakest point |
| Installation | Clone the repository, then `pip install -e .[mcp]` | Should be one command |
| GitHub page | Accurate but 572 lines long; the quick start comes at line 133 | Needs a rebuild |
| Agent skill | Strong on honest reporting; about 5,700 words to load each time | Split into a short core and reference pages |
| Graphics | Correct and traceable; the message is hard to see | Needs a redesign |
| Verification | 229 of 273 published values within 0.5% or 0.005; input hashes; tests on Windows and Linux | Very strong |
| Coding practice | No code style or type checks, no coverage figure; `lem.py` has 3,986 lines | Not yet state of the art |

## Steps

### 1. Easy to find and install

- [x] PyPI package `brink-slope` (the name `brink` belongs to another project),
      0.4.0 on 31 December 2026
- [x] Entry in the official MCP registry: `io.github.soranz84/brink`
- [x] Claude Code plugin with the skill and the MCP server
- [x] `llms.txt`
- [x] Short description of the input format for agents: a 4 KB guide and topics
      instead of 70 KB. Nine test sessions without a rejected draft, before 3 to 8
      per session
- [x] Shorter skill: a core page (1,300 words instead of 5,700) and eight
      reference pages loaded when needed

Done when a new computer needs one command to give an agent a working brink.

### 2. Graphics and GitHub page

- [x] Result figure: governing factor of safety and warnings on the figure,
      zoom to the slope, labels on the surfaces
- [x] Interactive HTML report, one file that works offline
- [x] README: result first, install command at the top, development details
      moved to other pages
- [x] Small website with documentation and examples

### 3. Speed

Decision: stay with Python and compile the slow core.

In two short profiles each trial surface took about 10 ms, including profiler
overhead. Cutting the sliding mass into slices took about 35% of the time for
circles and 58% for non-circular surfaces. That part is plain Python;
Spencer/GLE is already partly compiled with numba.

- [x] Prototype, 1 January 2027. A new profile corrected the numbers above: for
      Spencer on non-circular surfaces slicing took about 8% of the time and
      the solution itself 89%, most of it in the search for branch switches. A
      cheap test now avoids most of these searches: half the time for that
      search, a third less for a search with circles. Of 37,520 solves 9 are not
      bitwise the same; no factor of safety changes by more than 1e-12
      (relative). Slicing is 1.7 to 2.3 times faster
- [x] Shorter start-up: the engine (numba, SciPy) is loaded on first use. The
      MCP server answers after about 3.4 s instead of 6.0 s; most of the rest
      is the MCP library
- [x] numba is part of the normal installation (0.4.2), so the command agents
      run has the compiled kernels
- [ ] Rust for the core only if numba is not enough. No full rewrite: it would
      put the verification at risk.

### 4. Code quality

- [ ] Automatic code style and type checks, test coverage figure
- [ ] Split `lem.py` step by step, with the results unchanged

## Engine (in parallel)

- [x] Second Spencer/GLE solution on non-circular surfaces (#72, #78)
- [ ] Second optimisation on the models with Convex Surfaces Only and in
      brink's own format
- [ ] #85: Spencer and GLE too low

## Rules that stay

- Verification comes before features and speed. A faster kernel is accepted
  only if it reproduces the present results.
- brink runs locally without a cloud service.
- A result never appears without its status, warnings and settings.
- Files of other vendors are not published.
- Publishing a release needs the owner's approval.
