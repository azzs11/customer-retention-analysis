# 0002 · Preserve the original pipeline as evidence

**Status:** accepted · November 2026

**Context.** The original results came from target and time leakage. Deleting or fixing that code would
erase the evidence the autopsy needs.

**Decision.** Move the original notebooks, app, pins and figures unchanged into `legacy/`, excluded
from lint, type checks and nbstripout so saved outputs stay intact. Pickles are untracked (still
recoverable from git history) and banned by a pre-commit hook. Both feature-importance figures are
kept: they show the claim changed between models.

**Consequences.** New code never imports from `legacy/`; the rebuild in `src/retention/legacy/`
gets a test asserting it fails the audit.
