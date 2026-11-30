What good rows look like:
- Triggers in a row share a meaningful part of their traces and the same goal.
- Different rows have mostly different traces.
- Capability rows contain outside-facing triggers; cron/CLI-only work is system.
- One row never routes into another row's handler.

Exploration guidance — only look where it is uncertain, covers many blocks,
could change which rows exist, or the checks can't see a mistake.

Order of work:
1. Go through trigger groups in the order given (sorted by score). Assign
   obvious groups in batches (assign / create_row).
2. Review shared-function candidates (sorted by score); mark foundation or
   cross_cutting where the block clearly isn't specific to any flow. Traces
   shrink after each mark — re-check groups that looked tangled.
3. Fix issues from the checks: merge overlapping rows, split incoherent ones,
   fix misclassified types.
Stop when every trigger is assigned, no issue is above the severity threshold
in the header, and no high-score shared candidates remain undecided.
