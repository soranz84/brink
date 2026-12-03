# Contributing to brink

Thank you for your interest. brink is a safety-relevant engineering tool, so
contributions are judged first by whether they keep its results trustworthy.

## Ways to contribute

- **Report a problem** (wrong factor of safety, crash, unclear message):
  open an issue with the model file (brink YAML), the command you ran, the
  result JSON and, if you have one, the reference value and its source.
- **Add a verification case:** a benchmark with a published or independently
  computed result, re-encoded in brink's input format, with its source and
  the acceptance tolerance.
- **Improve the code or documentation:** open an issue first for anything
  beyond a small fix, so that the approach can be agreed.

## Rules for code changes

1. **Verify before claiming.** A change to the numerics needs a test with
   the input, the expected value, its source and the tolerance. Do not widen
   a tolerance to make a test pass; explain the discrepancy instead.
2. **Never present a failed calculation as a result.** Solvers return a
   status; a factor of safety is reported only when it converged.
3. **Document equations, units and sign conventions** next to the code.
4. **Keep the engine independent of the interface** (CLI, MCP server,
   plotting).
5. **Respect provenance and licences.** Do not add code or data you are not
   allowed to publish under the MIT licence. Third-party verification models
   and manuals (e.g. commercial programs' example files) must not be added to
   the repository; brink's own re-encodings and published reference values
   with citations are welcome.

## Development setup

```bash
git clone https://github.com/soranz84/brink.git
cd brink
pip install -e ".[dev,plot,mcp]"
python -m pytest
```

Tests that need the Rocscience verification models skip when the models are
not present (set `BRINK_VERIFICATION_MODELS` to their folder to run them).

## Conduct

Everyone taking part is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).
