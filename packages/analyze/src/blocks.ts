import type { FileDiff } from "@associations/core";
import { blockId, sha256 } from "./hash.js";
import { fileClass } from "./lang.js";
import {
  changedLineRanges,
  declarationSpans,
  mapRangesToDecls,
} from "./enclose.js";
import type {
  BlockKind,
  BlockStatus,
  CodeBlock,
  FileFacts,
  TagSpan,
} from "./types.js";

function overloadCounters(decls: TagSpan[]): Map<string, number> {
  const counts = new Map<string, number>();
  const assigned = new Map<string, number>();
  for (const d of [...decls].sort(
    (a, b) => a.start_line - b.start_line || a.name.localeCompare(b.name),
  )) {
    const namePath = `${d.kind}:${d.name}`;
    const n = counts.get(namePath) ?? 0;
    counts.set(namePath, n + 1);
    assigned.set(`${d.start_line}:${d.end_line}:${d.name}`, n);
  }
  return assigned;
}

function statusFor(
  diff: FileDiff,
  side: "old" | "new",
): BlockStatus {
  if (diff.status === "renamed" || diff.status === "copied") return "moved";
  if (diff.status === "added") return "added";
  if (diff.status === "deleted") return "deleted";
  return "modified";
}

function hunkFallback(
  sessionId: string,
  filePath: string,
  oldPath: string | null,
  ranges: Array<{ start: number; end: number }>,
  text: string,
  status: BlockStatus,
  side: "old" | "new",
): CodeBlock[] {
  const lines = text.split("\n");
  return ranges.map((r, i) => {
    const start = Math.max(1, r.start - 3);
    const end = Math.min(lines.length, r.end + 3);
    const namePath = `hunk:${start}-${end}`;
    return {
      id: blockId(filePath, namePath, i),
      session_id: sessionId,
      file_path: filePath,
      old_path: oldPath,
      name_path: namePath,
      overload_n: i,
      kind: "fallback_hunk" as BlockKind,
      status,
      start_line: start,
      end_line: end,
      side,
      content_sha: sha256(lines.slice(start - 1, end).join("\n")),
      is_diffed: true,
    };
  });
}

function fileSizedBlock(
  sessionId: string,
  filePath: string,
  oldPath: string | null,
  text: string,
  kind: BlockKind,
  status: BlockStatus,
  side: "old" | "new" | "both",
): CodeBlock {
  const lines = Math.max(1, text.split("\n").length);
  return {
    id: blockId(filePath, `${kind}:file`, 0),
    session_id: sessionId,
    file_path: filePath,
    old_path: oldPath,
    name_path: `${kind}:file`,
    overload_n: 0,
    kind,
    status,
    start_line: 1,
    end_line: lines,
    side,
    content_sha: sha256(text),
    is_diffed: true,
  };
}

export function blocksFromDiffFile(params: {
  sessionId: string;
  diff: FileDiff;
  oldText: string | null;
  newText: string | null;
  oldFacts: FileFacts | null;
  newFacts: FileFacts | null;
}): { blocks: CodeBlock[]; imports: unknown; exports: unknown } {
  const { sessionId, diff } = params;
  const filePath = diff.path;
  const oldPath = diff.old_path;
  const cls = fileClass(filePath);

  if (cls === "config" || cls === "generated") {
    const text = params.newText ?? params.oldText ?? "";
    return {
      blocks: [
        fileSizedBlock(
          sessionId,
          filePath,
          oldPath,
          text,
          "config",
          statusFor(diff, "new"),
          params.newText ? "new" : "old",
        ),
      ],
      imports: [],
      exports: [],
    };
  }
  if (cls === "docs") {
    const text = params.newText ?? params.oldText ?? "";
    return {
      blocks: [
        fileSizedBlock(
          sessionId,
          filePath,
          oldPath,
          text,
          "docs",
          statusFor(diff, "new"),
          params.newText ? "new" : "old",
        ),
      ],
      imports: [],
      exports: [],
    };
  }

  const oldText = params.oldText ?? "";
  const newText = params.newText ?? "";
  const ranges = changedLineRanges(oldText, newText);
  const blocks: CodeBlock[] = [];

  const buildSide = (
    facts: FileFacts | null,
    text: string,
    sideRanges: Array<{ start: number; end: number }>,
    side: "old" | "new",
    pathForId: string,
  ) => {
    if (!text && sideRanges.length === 0) return;
    if (!facts || facts.parse_error || facts.definitions.length === 0) {
      blocks.push(
        ...hunkFallback(
          sessionId,
          pathForId,
          oldPath,
          sideRanges.length ? sideRanges : [{ start: 1, end: Math.max(1, text.split("\n").length) }],
          text,
          statusFor(diff, side),
          side,
        ),
      );
      return;
    }
    const decls = declarationSpans(facts);
    const mapped = mapRangesToDecls(decls, sideRanges);
    if (mapped.length === 0) {
      blocks.push(
        ...hunkFallback(
          sessionId,
          pathForId,
          oldPath,
          sideRanges,
          text,
          statusFor(diff, side),
          side,
        ),
      );
      return;
    }
    const overloads = overloadCounters(decls);
    for (const d of mapped) {
      const namePath = `${d.kind}:${d.name}`;
      const n =
        overloads.get(`${d.start_line}:${d.end_line}:${d.name}`) ?? 0;
      blocks.push({
        id: blockId(pathForId, namePath, n),
        session_id: sessionId,
        file_path: pathForId,
        old_path: oldPath,
        name_path: namePath,
        overload_n: n,
        kind: d.kind as BlockKind,
        status: statusFor(diff, side),
        start_line: d.start_line,
        end_line: d.end_line,
        side,
        content_sha: sha256(
          text
            .split("\n")
            .slice(d.start_line - 1, d.end_line)
            .join("\n"),
        ),
        is_diffed: true,
      });
    }
  };

  if (diff.status === "deleted") {
    buildSide(params.oldFacts, oldText, ranges.old.length ? ranges.old : [{ start: 1, end: oldText.split("\n").length }], "old", oldPath ?? filePath);
  } else if (diff.status === "added") {
    buildSide(params.newFacts, newText, ranges.new.length ? ranges.new : [{ start: 1, end: newText.split("\n").length }], "new", filePath);
  } else {
    // modified / moved — prefer new-side decls for the live blocks
    buildSide(params.newFacts, newText, ranges.new, "new", filePath);
    if (blocks.length === 0) {
      buildSide(params.oldFacts, oldText, ranges.old, "old", oldPath ?? filePath);
    }
  }

  // Dedupe by id
  const byId = new Map<string, CodeBlock>();
  for (const b of blocks) byId.set(b.id, b);

  return {
    blocks: [...byId.values()],
    imports: params.newFacts?.imports ?? params.oldFacts?.imports ?? [],
    exports: params.newFacts?.exports ?? params.oldFacts?.exports ?? [],
  };
}
