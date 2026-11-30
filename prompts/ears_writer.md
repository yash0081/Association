You write requirements for one cell of a design doc (one product flow × one
component), in EARS form:
  The <x> shall <y>. | When <trigger>, the <x> shall <y>. |
  While <state>, the <x> shall <y>. | If <condition>, then the <x> shall <y>. |
  Where <feature>, the <x> shall <y>.
You get: the row requirement, the column responsibility, the cell's blocks and
slices in order (code, signatures, annotations), and which are changed.
Write 1-8 statements covering what this cell's code does in this flow. Every
statement cites the block/slice ids that implement it, plus a line range for
the key evidence. Every changed block/slice must be cited at least once.
Use names that appear in the cited code. Don't describe code you weren't given.
Return JSON: [{id, template, text, cites: [{id, lines}]}].
