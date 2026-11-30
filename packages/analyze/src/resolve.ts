import type { CodeBlock, DepEdge, FileFacts, Resolution } from "./types.js";

function mapConfidence(raw?: string): Resolution {
  if (!raw) return "unknown";
  const u = raw.toUpperCase();
  if (u === "EXTRACTED" || u === "KNOWN") return "known";
  if (u === "AMBIGUOUS") return "ambiguous";
  if (u === "INFERRED") return "known";
  return "unknown";
}

/**
 * Thin resolver: tree fact → same-file defs → imports →
 * (receiver.method left as ambiguous if many).
 */
export function resolveFileEdges(params: {
  filePath: string;
  facts: FileFacts;
  blocksByFile: Map<string, CodeBlock[]>;
  /** name → definition block ids across project */
  defsByName: Map<string, string[]>;
}): DepEdge[] {
  const { facts, filePath, blocksByFile, defsByName } = params;
  const localBlocks = blocksByFile.get(filePath) ?? [];
  const edges: DepEdge[] = [];

  const blockCovering = (line: number): CodeBlock | null => {
    let best: CodeBlock | null = null;
    let span = Infinity;
    for (const b of localBlocks) {
      if (b.start_line <= line && b.end_line >= line) {
        const s = b.end_line - b.start_line;
        if (s < span) {
          best = b;
          span = s;
        }
      }
    }
    return best;
  };

  const localDefByName = new Map<string, CodeBlock[]>();
  for (const b of localBlocks) {
    const name = b.name_path.split(":").slice(1).join(":") || b.name_path;
    const list = localDefByName.get(name) ?? [];
    list.push(b);
    localDefByName.set(name, list);
    // also bare name from "function:foo"
    const bare = b.name_path.includes(":")
      ? b.name_path.split(":").pop()!
      : b.name_path;
    const list2 = localDefByName.get(bare) ?? [];
    if (!list2.includes(b)) list2.push(b);
    localDefByName.set(bare, list2);
  }

  // contains edges from class → method by line nesting
  for (const outer of localBlocks) {
    if (outer.kind !== "class" && outer.kind !== "interface") continue;
    for (const inner of localBlocks) {
      if (inner.id === outer.id) continue;
      if (
        inner.start_line >= outer.start_line &&
        inner.end_line <= outer.end_line &&
        inner.end_line - inner.start_line < outer.end_line - outer.start_line
      ) {
        edges.push({
          from_block: outer.id,
          to_block: inner.id,
          kind: "contains",
          resolution: "known",
          strength: 1,
          name: inner.name_path,
        });
      }
    }
  }

  // imports → file-level edges recorded as type imports against imported names' defs
  for (const imp of facts.imports) {
    for (const name of imp.names) {
      const targets = defsByName.get(name) ?? [];
      const from = localBlocks[0];
      if (!from) continue;
      if (targets.length === 1) {
        edges.push({
          from_block: from.id,
          to_block: targets[0]!,
          kind: "imports",
          resolution: "known",
          strength: 0.9,
          name,
        });
      } else if (targets.length > 1) {
        for (const t of targets.slice(0, 5)) {
          edges.push({
            from_block: from.id,
            to_block: t,
            kind: "imports",
            resolution: "ambiguous",
            strength: 0.4,
            name,
          });
        }
      }
    }
  }

  // calls / type refs
  for (const ref of facts.references) {
    if (ref.kind !== "call" && ref.kind !== "type" && ref.kind !== "name") {
      continue;
    }
    const from = blockCovering(ref.start_line);
    if (!from) continue;
    const kind = ref.kind === "type" ? "type_ref" : "calls";

    const sameFile = localDefByName.get(ref.name) ?? [];
    if (sameFile.length === 1) {
      edges.push({
        from_block: from.id,
        to_block: sameFile[0]!.id,
        kind,
        resolution: "known",
        strength: 1,
        name: ref.name,
      });
      continue;
    }
    if (sameFile.length > 1) {
      for (const t of sameFile) {
        edges.push({
          from_block: from.id,
          to_block: t.id,
          kind,
          resolution: "ambiguous",
          strength: 0.45,
          name: ref.name,
        });
      }
      continue;
    }

    // follow import names
    const imported = facts.imports.some((i) => i.names.includes(ref.name));
    const global = defsByName.get(ref.name) ?? [];
    if (imported && global.length === 1) {
      edges.push({
        from_block: from.id,
        to_block: global[0]!,
        kind,
        resolution: "known",
        strength: 0.85,
        name: ref.name,
      });
    } else if (global.length === 1) {
      edges.push({
        from_block: from.id,
        to_block: global[0]!,
        kind,
        resolution: mapConfidence("INFERRED"),
        strength: 0.65,
        name: ref.name,
      });
    } else if (global.length > 1) {
      for (const t of global.slice(0, 5)) {
        edges.push({
          from_block: from.id,
          to_block: t,
          kind,
          resolution: "ambiguous",
          strength: 0.35,
          name: ref.name,
        });
      }
    }
    // else unknown — no edge
  }

  // shared_state: simple same-name read/write across blocks via reference.name
  const nameLines = new Map<string, number[]>();
  for (const ref of facts.references) {
    if (ref.kind !== "name" && ref.kind !== "call") continue;
    const list = nameLines.get(ref.name) ?? [];
    list.push(ref.start_line);
    nameLines.set(ref.name, list);
  }
  for (const [name, lines] of nameLines) {
    const owners = [
      ...new Set(
        lines
          .map((ln) => blockCovering(ln)?.id)
          .filter((x): x is string => Boolean(x)),
      ),
    ];
    if (owners.length < 2) continue;
    for (let i = 0; i < owners.length; i++) {
      for (let j = i + 1; j < owners.length; j++) {
        edges.push({
          from_block: owners[i]!,
          to_block: owners[j]!,
          kind: "shared_state",
          resolution: "known",
          strength: 0.5,
          name,
        });
      }
    }
  }

  return edges;
}

export function strengthRank(edge: DepEdge): number {
  if (edge.resolution !== "known") return 0;
  return edge.strength;
}
