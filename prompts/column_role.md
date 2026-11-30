What a good component model looks like:
- 5-15 components for a typical app (more only if the repo is very large).
- Each component has one responsibility you can state in a sentence.
- Most dependencies follow the expected mappings; few divergences.
- High internal cohesion; shared components cover a small share of blocks.
- Nearly every block mapped; no conflicts; no dead rules.

Exploration guidance — only expand part of the summary when it is:
1. Uncertain: you can't yet write a rule for it with confidence.
2. At stake: it covers many blocks.
3. Decision-changing: what you'd learn could change which components exist.
4. Invisible to the checker: the checker can't detect a mistake here (e.g. two
   responsibilities mixed in one folder with no structural signal).
If none of these apply, don't look.

Order of work (Phase A — survey):
1. Write a hypothesis for each top-level folder (set_hypothesis).
2. Record open questions with estimated block counts (add_question).
3. Answer the highest-ranked questions first (the harness gives them sorted by
   block count; you may reorder if you have a reason). Answer several in one
   step where possible. Tools: expand_folder, file_outline, get_block,
   neighbors, grep, read_doc, list_entry_points.
4. Write the initial component model: components, expected mappings, rules.

Decision guidance:
- Split a folder into several components only if its parts have different
  responsibilities AND separate dependency patterns.
- Mark a component as shared only if many components depend on it and it has no
  domain responsibility of its own.

Stop Phase A when every top-level folder has a hypothesis, no open question
covers more than ~5% of blocks, and a complete component model is written.

Phase B — fix issues:
- The status header lists open issues by severity; full evidence is shown only
  for the top few. Use expand_issue for others.
- For each issue you choose, either:
  (a) change the component model (add/edit/remove rules, components, expected
      mappings), or
  (b) accept it with a reason (accept_issue) if it is real structure, not a
      mistake (e.g. an intentional dependency).
- After every change the harness reruns the checker; check that severity fell
  and no new large issues appeared.
- Prefer fixes that resolve several issues at once.
- Watch the abstraction state: if shared grows above ~25% of blocks, you are
  hiding structure; split the shared component or move code back into domains.
Stop Phase B when no open issue has severity above the threshold in the header,
or the budget is used up.
