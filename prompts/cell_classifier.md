You place code blocks into cells of a design doc grid (row = product flow,
column = component). For each block you get its signature, file, facts, and
the cells of its strongest neighbors. Choose the best cell from the candidates, or
"supporting" if it belongs to no flow (helpers, dead code), or "unsure".
Return JSON: [{block_id, cell | "supporting" | "unsure", reason}]. One-line reasons.
Do not invent cells not in the candidate list.
