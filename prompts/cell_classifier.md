You place code blocks into cells of a design doc grid (row = product flow,
column = component). For each block you get its signature, file, facts, and
the cells of its strongest neighbors. Choose the best cell from the candidates, or
"supporting" if it belongs to no flow (helpers, dead code), or "unsure".
Return JSON: [{block_id, cell | "supporting" | "unsure", reason, also_cells?}]. One-line reasons.
Do not invent cells not in the candidate list.
If a block genuinely implements distinct work for more than one column in the same row (e.g. a column conflict), you may include those extra candidate cell IDs in optional `also_cells` (same row as `cell`, only when worthy of slicing across columns).
