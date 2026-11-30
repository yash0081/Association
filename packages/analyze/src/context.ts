import type Database from "better-sqlite3";
import { reverseIndexFiles } from "./symbols.js";
import { strengthRank } from "./resolve.js";
import type { CodeBlock, ContextLink, DepEdge } from "./types.js";

const IN_FANIN_CAP = 25;

/**
 * One-degree undiffed context for diffed blocks.
 * Outgoing: cheap known edges. Incoming: reverse index, capped, known only.
 */
export function gatherContext(params: {
  db: Database.Database;
  projectId: string;
  diffBlocks: CodeBlock[];
  allBlocks: Map<string, CodeBlock>;
  edges: DepEdge[];
}): ContextLink[] {
  const { db, projectId, diffBlocks, allBlocks, edges } = params;
  const diffIds = new Set(diffBlocks.map((b) => b.id));
  const links: ContextLink[] = [];
  const seen = new Set<string>();

  const add = (link: ContextLink) => {
    const k = `${link.diff_block_id}|${link.context_block_id}|${link.direction}`;
    if (seen.has(k)) return;
    seen.add(k);
    links.push(link);
  };

  const known = edges.filter((e) => e.resolution === "known");

  for (const b of diffBlocks) {
    // outgoing
    for (const e of known) {
      if (e.from_block !== b.id) continue;
      if (diffIds.has(e.to_block)) continue;
      const target = allBlocks.get(e.to_block);
      if (!target || target.is_diffed) continue;
      add({
        diff_block_id: b.id,
        context_block_id: e.to_block,
        direction: "out",
        strength: strengthRank(e),
        edge_kind: e.kind,
      });
    }

    // incoming via reverse index on symbol bare name
    const bare = b.name_path.includes(":")
      ? b.name_path.split(":").pop()!
      : b.name_path;
    const files = reverseIndexFiles(db, projectId, bare, IN_FANIN_CAP);
    for (const f of files) {
      for (const e of known) {
        if (e.to_block !== b.id) continue;
        if (diffIds.has(e.from_block)) continue;
        const src = allBlocks.get(e.from_block);
        if (!src || src.is_diffed) continue;
        if (src.file_path !== f.file_path) continue;
        add({
          diff_block_id: b.id,
          context_block_id: e.from_block,
          direction: "in",
          strength: strengthRank(e) * Math.min(1, f.count / 10),
          edge_kind: e.kind,
        });
      }
    }
  }

  return links.sort((a, b) => b.strength - a.strength);
}
