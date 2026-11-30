import type Database from "better-sqlite3";
import type { CodeBlock, ContextLink, DepEdge } from "./types.js";

export function clearSessionAnalysis(
  db: Database.Database,
  sessionId: string,
): void {
  db.prepare(`DELETE FROM blocks WHERE session_id = ?`).run(sessionId);
  db.prepare(`DELETE FROM file_meta WHERE session_id = ?`).run(sessionId);
  db.prepare(`DELETE FROM edges WHERE session_id = ?`).run(sessionId);
  db.prepare(`DELETE FROM context_links WHERE session_id = ?`).run(sessionId);
}

export function persistBlocks(
  db: Database.Database,
  blocks: CodeBlock[],
): void {
  const stmt = db.prepare(
    `INSERT OR REPLACE INTO blocks
     (id, session_id, file_path, old_path, name_path, overload_n, kind, status,
      start_line, end_line, side, content_sha, is_diffed)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  );
  const tx = db.transaction((rows: CodeBlock[]) => {
    for (const b of rows) {
      stmt.run(
        b.id,
        b.session_id,
        b.file_path,
        b.old_path,
        b.name_path,
        b.overload_n,
        b.kind,
        b.status,
        b.start_line,
        b.end_line,
        b.side,
        b.content_sha,
        b.is_diffed ? 1 : 0,
      );
    }
  });
  tx(blocks);
}

export function persistFileMeta(
  db: Database.Database,
  sessionId: string,
  filePath: string,
  imports: unknown,
  exports: unknown,
): void {
  db.prepare(
    `INSERT OR REPLACE INTO file_meta (session_id, file_path, imports_json, exports_json)
     VALUES (?, ?, ?, ?)`,
  ).run(sessionId, filePath, JSON.stringify(imports), JSON.stringify(exports));
}

export function persistEdges(
  db: Database.Database,
  sessionId: string,
  edges: DepEdge[],
): void {
  const stmt = db.prepare(
    `INSERT INTO edges (session_id, from_block, to_block, kind, resolution, strength, name)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
  );
  const tx = db.transaction((rows: DepEdge[]) => {
    for (const e of rows) {
      stmt.run(
        sessionId,
        e.from_block,
        e.to_block,
        e.kind,
        e.resolution,
        e.strength,
        e.name,
      );
    }
  });
  tx(edges);
}

export function persistContext(
  db: Database.Database,
  sessionId: string,
  links: ContextLink[],
): void {
  const stmt = db.prepare(
    `INSERT INTO context_links
     (session_id, diff_block_id, context_block_id, direction, strength, edge_kind)
     VALUES (?, ?, ?, ?, ?, ?)`,
  );
  const tx = db.transaction((rows: ContextLink[]) => {
    for (const l of rows) {
      stmt.run(
        sessionId,
        l.diff_block_id,
        l.context_block_id,
        l.direction,
        l.strength,
        l.edge_kind,
      );
    }
  });
  tx(links);
}

export function listBlocks(
  db: Database.Database,
  sessionId: string,
): CodeBlock[] {
  const rows = db
    .prepare(`SELECT * FROM blocks WHERE session_id = ?`)
    .all(sessionId) as Array<Record<string, unknown>>;
  return rows.map((r) => ({
    id: String(r.id),
    session_id: String(r.session_id),
    file_path: String(r.file_path),
    old_path: (r.old_path as string | null) ?? null,
    name_path: String(r.name_path),
    overload_n: Number(r.overload_n),
    kind: r.kind as CodeBlock["kind"],
    status: r.status as CodeBlock["status"],
    start_line: Number(r.start_line),
    end_line: Number(r.end_line),
    side: r.side as CodeBlock["side"],
    content_sha: String(r.content_sha),
    is_diffed: Boolean(r.is_diffed),
  }));
}

export function contextCounts(
  db: Database.Database,
  sessionId: string,
): Map<string, number> {
  const rows = db
    .prepare(
      `SELECT diff_block_id, COUNT(*) AS n FROM context_links
       WHERE session_id = ? GROUP BY diff_block_id`,
    )
    .all(sessionId) as Array<{ diff_block_id: string; n: number }>;
  return new Map(rows.map((r) => [r.diff_block_id, r.n]));
}
