import type { BlockKind, FileFacts, TagSpan } from "./types.js";

const DECL_KINDS = new Set<BlockKind>([
  "function",
  "method",
  "class",
  "type",
  "enum",
  "interface",
]);

export function declarationSpans(facts: FileFacts): TagSpan[] {
  return facts.definitions.filter(
    (d) => d.role === "definition" && DECL_KINDS.has(d.kind as BlockKind),
  );
}

/** Innermost declaration that fully contains [lo, hi] (1-based inclusive). */
export function innermostContaining(
  decls: TagSpan[],
  lo: number,
  hi: number,
): TagSpan | null {
  let best: TagSpan | null = null;
  let bestSpan = Number.POSITIVE_INFINITY;
  for (const d of decls) {
    if (d.start_line <= lo && d.end_line >= hi) {
      const span = d.end_line - d.start_line;
      if (span < bestSpan) {
        best = d;
        bestSpan = span;
      }
    }
  }
  return best;
}

/**
 * Map each changed line range to one or more declarations.
 * A range covering several decls → one entry per decl (never file-sized).
 */
export function mapRangesToDecls(
  decls: TagSpan[],
  ranges: Array<{ start: number; end: number }>,
): TagSpan[] {
  const hit = new Map<string, TagSpan>();
  for (const r of ranges) {
    const overlapping = decls.filter(
      (d) => d.start_line <= r.end && d.end_line >= r.start,
    );
    if (overlapping.length === 0) {
      const inner = innermostContaining(decls, r.start, r.end);
      if (inner) hit.set(key(inner), inner);
      continue;
    }
    // Prefer decls that intersect the range; if many, keep each (not the outer class alone
    // when methods are also hit — drop a decl if a strictly nested decl also hits).
    for (const d of overlapping) {
      const nested = overlapping.some(
        (o) =>
          o !== d &&
          o.start_line >= d.start_line &&
          o.end_line <= d.end_line &&
          o.end_line - o.start_line < d.end_line - d.start_line,
      );
      if (!nested) hit.set(key(d), d);
    }
  }
  return [...hit.values()].sort(
    (a, b) => a.start_line - b.start_line || a.name.localeCompare(b.name),
  );
}

function key(d: TagSpan): string {
  return `${d.kind}:${d.name}:${d.start_line}:${d.end_line}`;
}

/** Changed line ranges from a simple LCS-free line diff of old vs new text. */
export function changedLineRanges(
  oldText: string,
  newText: string,
): { old: Array<{ start: number; end: number }>; new: Array<{ start: number; end: number }> } {
  const a = oldText.split("\n");
  const b = newText.split("\n");
  // Myers-lite: mark lines not present as a set membership heuristic for ranges.
  // For block enclosure we only need approximate contiguous change runs.
  const aSet = new Map<string, number>();
  for (const line of a) aSet.set(line, (aSet.get(line) ?? 0) + 1);
  const bSet = new Map<string, number>();
  for (const line of b) bSet.set(line, (bSet.get(line) ?? 0) + 1);

  const mark = (
    lines: string[],
    other: Map<string, number>,
  ): Array<{ start: number; end: number }> => {
    const changed: boolean[] = lines.map((line) => {
      const n = other.get(line) ?? 0;
      if (n > 0) {
        other.set(line, n - 1);
        return false;
      }
      return true;
    });
    const ranges: Array<{ start: number; end: number }> = [];
    let i = 0;
    while (i < changed.length) {
      if (!changed[i]) {
        i++;
        continue;
      }
      const start = i + 1;
      while (i < changed.length && changed[i]) i++;
      ranges.push({ start, end: i });
    }
    return ranges;
  };

  return {
    old: mark(a, new Map(bSet)),
    new: mark(b, new Map(aSet)),
  };
}
