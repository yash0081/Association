You are writing the high-level design (HLD) skeleton for a code change: the order
in which a reader should learn it. The doc is in REPLAY ORDER: the order a person
would rebuild the change from scratch, so everything used is introduced before
what uses it.

You get rows (product flows), columns (components), a grid of block counts, and
dependency counts between rows and between columns within each row.

Produce:
1. Row order, with a one-line reason per row.
2. For each row, the order of its columns (only columns with blocks in that
   row), with a one-line reason where it isn't obvious from dependencies.
3. For each row: a 2-4 sentence overview (what the flow does, start to finish).
4. For each column: a 1-2 sentence responsibility statement.

Rules:
- Foundation rows first; rows others depend on before their dependents;
  cross-cutting rows right after their first user.
- Within a row, dependencies before dependents. If there is a cycle, put first
  the column the rest of the cycle depends on most, and say so.
- Follow the dependency counts given; when you go against them, state why.
- Output only JSON matching the schema.
