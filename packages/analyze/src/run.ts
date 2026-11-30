import type Database from "better-sqlite3";
import {
  diffProject,
  getOpenSession,
  getProject,
  getSession,
  type IndexSession,
  type Project,
} from "@associations/core";
import { blocksFromDiffFile } from "./blocks.js";
import { getCachedFacts, putCachedFacts } from "./cache.js";
import { gatherContext } from "./context.js";
import { listCodeFiles, readBaseFile, readWorktreeFile } from "./files.js";
import { blockId, sha256 } from "./hash.js";
import { initParser, parseFilesParallel } from "./parser.js";
import {
  clearSessionAnalysis,
  contextCounts,
  listBlocks,
  persistBlocks,
  persistContext,
  persistEdges,
  persistFileMeta,
} from "./persist.js";
import { resolveFileEdges } from "./resolve.js";
import { defsByNameIndex, upsertSymbolsFromFacts } from "./symbols.js";
import type { CodeBlock, DepEdge, FileFacts } from "./types.js";

function undiffedBlocksFromFacts(
  sessionId: string,
  filePath: string,
  facts: FileFacts,
  text: string,
): CodeBlock[] {
  const decls = facts.definitions.filter((d) => d.role === "definition");
  const counts = new Map<string, number>();
  const out: CodeBlock[] = [];
  for (const d of decls) {
    const namePath = `${d.kind}:${d.name}`;
    const n = counts.get(namePath) ?? 0;
    counts.set(namePath, n + 1);
    out.push({
      id: blockId(filePath, namePath, n),
      session_id: sessionId,
      file_path: filePath,
      old_path: null,
      name_path: namePath,
      overload_n: n,
      kind: d.kind as CodeBlock["kind"],
      status: "modified",
      start_line: d.start_line,
      end_line: d.end_line,
      side: "new",
      content_sha: sha256(
        text
          .split("\n")
          .slice(d.start_line - 1, d.end_line)
          .join("\n"),
      ),
      is_diffed: false,
    });
  }
  return out;
}

export interface AnalyzeResult {
  session_id: string;
  project_id: string;
  diff_blocks: number;
  context_blocks: number;
  edges: number;
  context_links: number;
  parses: number;
  cache_hits: number;
}

export async function analyzeProject(
  db: Database.Database,
  projectId: string,
  opts?: { fullIndex?: boolean; sessionId?: string },
): Promise<AnalyzeResult> {
  const project = getProject(db, projectId);
  if (!project) throw new Error(`unknown project ${projectId}`);
  const session = opts?.sessionId
    ? getSession(db, opts.sessionId)
    : getOpenSession(db, projectId);
  if (!session) throw new Error(`no open session for ${projectId}`);

  await initParser();
  const stats = { parses: 0, cacheHits: 0 };
  clearSessionAnalysis(db, session.id);

  const diff = diffProject(db, projectId, session.id);
  const allBlocks = new Map<string, CodeBlock>();
  const blocksByFile = new Map<string, CodeBlock[]>();
  const factsByPath = new Map<string, FileFacts>();
  const textByPath = new Map<string, string>();

  // Parse changed files (old + new) in parallel batches
  const toParse: Array<{ path: string; text: string; key: string }> = [];
  for (const f of diff.files) {
    const newText = readWorktreeFile(project.root_path, f.path);
    const oldRel = f.old_path ?? f.path;
    const oldText = readBaseFile(project.root_path, session, oldRel);
    if (newText != null) {
      textByPath.set(f.path, newText);
      toParse.push({ path: f.path, text: newText, key: `new:${f.path}` });
    }
    if (oldText != null) {
      toParse.push({ path: oldRel, text: oldText, key: `old:${oldRel}` });
    }
  }

  const unique = new Map<string, { path: string; text: string }>();
  for (const t of toParse) {
    const h = sha256(t.text);
    if (!unique.has(h)) unique.set(h, { path: t.path, text: t.text });
  }
  const parsed = await parseFilesParallel([...unique.values()], 8);
  for (const facts of parsed) {
    const cached = getCachedFacts(db, facts.content_sha);
    if (cached) stats.cacheHits++;
    else {
      putCachedFacts(db, facts);
      stats.parses++;
    }
  }
  // map path → facts via content
  const bySha = new Map(parsed.map((f) => [f.content_sha, f]));

  for (const f of diff.files) {
    const newText = textByPath.get(f.path) ?? null;
    const oldRel = f.old_path ?? f.path;
    const oldText = readBaseFile(project.root_path, session, oldRel);
    const newFacts =
      newText != null ? bySha.get(sha256(newText)) ?? null : null;
    const oldFacts =
      oldText != null ? bySha.get(sha256(oldText)) ?? null : null;
    if (newFacts) factsByPath.set(f.path, { ...newFacts, path: f.path });

    const { blocks, imports, exports } = blocksFromDiffFile({
      sessionId: session.id,
      diff: f,
      oldText,
      newText,
      oldFacts: oldFacts ? { ...oldFacts, path: oldRel } : null,
      newFacts: newFacts ? { ...newFacts, path: f.path } : null,
    });
    for (const b of blocks) {
      allBlocks.set(b.id, b);
      const list = blocksByFile.get(b.file_path) ?? [];
      list.push(b);
      blocksByFile.set(b.file_path, list);
    }
    persistFileMeta(db, session.id, f.path, imports, exports);
    if (newFacts) {
      upsertSymbolsFromFacts(db, projectId, { ...newFacts, path: f.path }, blocks);
    }
  }

  if (opts?.fullIndex) {
    await fullIndexSymbols(db, project, session, stats, allBlocks, blocksByFile, factsByPath, textByPath);
  }

  // Ensure defs index includes current session blocks
  let defs = defsByNameIndex(db, projectId);
  // Also index local session blocks into defs map
  for (const b of allBlocks.values()) {
    const bare = b.name_path.includes(":")
      ? b.name_path.split(":").pop()!
      : b.name_path;
    const list = defs.get(bare) ?? [];
    if (!list.includes(b.id)) list.push(b.id);
    defs.set(bare, list);
  }

  // Seed undiffed declaration blocks from parsed files so call targets exist
  for (const [rel, facts] of factsByPath) {
    const text = textByPath.get(rel) ?? "";
    for (const b of undiffedBlocksFromFacts(session.id, rel, facts, text)) {
      if (allBlocks.has(b.id)) continue;
      // Don't overwrite a diffed block with undiffed
      allBlocks.set(b.id, b);
      const list = blocksByFile.get(rel) ?? [];
      if (!list.some((x) => x.id === b.id)) {
        list.push(b);
        blocksByFile.set(rel, list);
      }
    }
  }
  const edges: DepEdge[] = [];
  for (const [filePath, facts] of factsByPath) {
    edges.push(
      ...resolveFileEdges({
        filePath,
        facts,
        blocksByFile,
        defsByName: defs,
      }),
    );
  }

  const diffBlocks = [...allBlocks.values()].filter((b) => b.is_diffed);
  const links = gatherContext({
    db,
    projectId,
    diffBlocks,
    allBlocks,
    edges,
  });

  persistBlocks(db, [...allBlocks.values()]);
  persistEdges(db, session.id, edges);
  persistContext(db, session.id, links);

  return {
    session_id: session.id,
    project_id: projectId,
    diff_blocks: diffBlocks.length,
    context_blocks: [...allBlocks.values()].filter((b) => !b.is_diffed).length,
    edges: edges.length,
    context_links: links.length,
    parses: stats.parses,
    cache_hits: stats.cacheHits,
  };
}

async function fullIndexSymbols(
  db: Database.Database,
  project: Project,
  session: IndexSession,
  stats: { parses: number; cacheHits: number },
  allBlocks: Map<string, CodeBlock>,
  blocksByFile: Map<string, CodeBlock[]>,
  factsByPath: Map<string, FileFacts>,
  textByPath: Map<string, string>,
): Promise<void> {
  const files = listCodeFiles(project.root_path);
  const batch: Array<{ path: string; text: string }> = [];
  for (const rel of files) {
    const text = readWorktreeFile(project.root_path, rel);
    if (text == null) continue;
    textByPath.set(rel, text);
    const sha = sha256(text);
    const cached = getCachedFacts(db, sha);
    if (cached) {
      stats.cacheHits++;
      factsByPath.set(rel, { ...cached, path: rel });
      continue;
    }
    batch.push({ path: rel, text });
  }
  if (batch.length) {
    const parsed = await parseFilesParallel(batch, 8);
    stats.parses += parsed.length;
    for (const facts of parsed) {
      putCachedFacts(db, facts);
      factsByPath.set(facts.path, facts);
    }
  }

  for (const [rel, facts] of factsByPath) {
    const text = textByPath.get(rel) ?? "";
    const blocks = undiffedBlocksFromFacts(session.id, rel, facts, text);
    for (const b of blocks) {
      if (!allBlocks.has(b.id)) {
        allBlocks.set(b.id, b);
        const list = blocksByFile.get(rel) ?? [];
        list.push(b);
        blocksByFile.set(rel, list);
      }
    }
    upsertSymbolsFromFacts(
      db,
      project.id,
      facts,
      blocksByFile.get(rel) ?? [],
    );
  }
}

export function getAnalyzeSummary(
  db: Database.Database,
  sessionId: string,
): {
  blocks: CodeBlock[];
  context_counts: Record<string, number>;
} {
  const blocks = listBlocks(db, sessionId);
  const counts = contextCounts(db, sessionId);
  return {
    blocks,
    context_counts: Object.fromEntries(counts),
  };
}
