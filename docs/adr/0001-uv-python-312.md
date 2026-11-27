# 0001 · uv and Python 3.12

**Status:** accepted · November 2026

**Context.** The old `requirements.txt` had conflicting pins and failed to install on current Python.
The planned scientific stack (PyMC-Marketing, LightGBM, lifelines) supports new Python releases late.

**Decision.** uv with `pyproject.toml` + `uv.lock`; Python pinned to 3.12 (`>=3.12,<3.14`).
Dependencies are added only when code needs them.

**Consequences.** One command (`uv sync --locked`) reproduces the environment; raising the Python
ceiling is a deliberate change once the stack supports it.
