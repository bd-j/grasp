# Project: Smoothing

## Overview

Python package with  differentiable methods for smoothing 1D stellar and galaxy
spectral models.  Several smoothing kernels and pixelization techniques are
supplied.  This is a port of astro-sedpy.smoothing (also available at ~/Projects/sedpy)

## Language

- Use American English (centered instead of centred)
- Avoid jargon, unless the term is defined in documentation ('reading', 'warp', etc...)

## Commits & PRs

- **Commit message prefix**: use `[Area]` prefix matching the scope, e.g. `[CLI] Add ...`, `[CLI] Fix ...`, `[Inference] ...`.
- **PR title**: short (under 70 chars), same `[Area]` prefix convention.
- **PR description**: keep it casual. Include a `## Summary` with a few bullet points and real CLI/code **examples** from manual testing (copy-paste terminal output). No need for a formal "Test plan" section. Call out breaking changes explicitly if any. It is important to document any decision taken in the PR or instructions provided in the prompt while working on the PR, ideally with the rationale behind it.

## Tech stack
- Python with scipy, numpy, jax
- jupyter for notebooks and ipython convenience
- Use a custom mamba environment called 'grasp' (`~/miniforge3/envs/grasp/bin/python`), with `grasp-spec` installed in editable mode from this repo

## Code standards
- Use `__all__`
- use numpydoc docstrings in methods
- use inline comments to describe what a code block is doing.

### Simplicity is the #1 priority

- No premature abstractions. No unnecessary generalization.
- Don't implement features until they're actually needed.
- Don't accept parameters without a use case.
- No redundant `try`/`except` - don't catch errors already handled up the call stack.
- Prefer strictness now, relax later.
- However, when two methods are possible to accomplish a given task, lean
  towards including both with a user selectable option unless one is obviously
  always better.

### Follow Python 3.10+ idioms

- `match`/`case` over `if`/`elif` chains when dispatching on a value.
- `str | None` not `Optional[str]`.
- f-strings over `.format()` or `%`.
- Comprehensions over `map`/`filter` with lambdas.

## Structure
- PLAN.md - implementation plan: current design, phases, decisions, open questions
- doc/ - markdowns with documentation
- doc/dev-history.md - superseded designs and why they changed (not part of the manual)
- doc/notebooks - ipynb with examples
- src/grasp - source code (package `grasp`)
- tests/ - tests

## Plan, docs and history
- `PLAN.md` and `doc/*.md` describe only the current design and code. When a design, value or idea is superseded or dropped, remove it from them and add a short entry to `doc/dev-history.md`: what it was, what replaced it, and why (with the measurement, if there was one).
- Before revisiting a design decision, read `doc/dev-history.md`. It records options already tried or rejected, and the lessons from them.
- Put empty lines between markdown list items.

## Testing conventions
- place in tests/ directory
- use pytest
- test spectra in tests/data
- timing tests are to be included in tests/ as well.

## Always do
- Update the relevant test when changing behavior.
- Update relevant documentation when changing behavior.

## Never do
- Commit files over 1MB unless specifically told to.
- Add new dependencies without flagging in the PR description.