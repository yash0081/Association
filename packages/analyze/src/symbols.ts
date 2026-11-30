import type Database from "better-sqlite3";
import type { CodeBlock, FileFacts } from "./types.js";

export function upsertSymbolsFromFacts(
  db: Database.Database,
  projectId: string,
  facts: FileFacts,
  blocks: CodeBlock[],
): void {
  db.prepare(
    `DELETE FROM symbols WHERE project_id = ? AND file_path = ?`,
  ).run(projectId, facts.path);
  db.prepare(
    `DELETE FROM symbol_refs WHERE project_id = ? AND file_path = ?`,
  ).run(projectId, facts.path);

  const insertSym = db.prepare(
    `INSERT INTO symbols (project_id, name, file_path, block_id, kind, start_line, end_line)
     VALUES (?, ?, ?, ?, ?, ?, ?)`,
  );
  const insertRef = db.prepare(
    `INSERT INTO symbol_refs (project_id, name, file_path, block_id, line)
     VALUES (?, ?, ?, ?, ?)`,
  );

  const cover = (line: number): string | null => {
    let best: CodeBlock | null = null;
    let span = Infinity;
    for (const b of blocks) {
      if (b.file_path !== facts.path) continue;
      if (b.start_line <= line && b.end_line >= line) {
        const s = b.end_line - b.start_line;
        if (s < span) {
          best = b;
          span = s;
        }
      }
    }
    return best?.id ?? null;
  };

  for (const d of facts.definitions) {
    insertSym.run(
      projectId,
      d.name,
      facts.path,
      cover(d.start_line),
      d.kind,
      d.start_line,
      d.end_line,
    );
  }
  for (const r of facts.references) {
    insertRef.run(
      projectId,
      r.name,
      facts.path,
      cover(r.start_line),
      r.start_line,
    );
  }
}

export function defsByNameIndex(
  db: Database.Database,
  projectId: string,
): Map<string, string[]> {
  const rows = db
    .prepare(
      `SELECT name, block_id FROM symbols WHERE project_id = ? AND block_id IS NOT NULL`,
    )
    .all(projectId) as Array<{ name: string; block_id: string }>;
  const m = new Map<string, string[]>();
  for (const r of rows) {
    const list = m.get(r.name) ?? [];
    if (!list.includes(r.block_id)) list.push(r.block_id);
    m.set(r.name, list);
  }
  return m;
}

export function reverseIndexFiles(
  db: Database.Database,
  projectId: string,
  name: string,
  limit = 40,
): Array<{ file_path: string; count: number }> {
  return db
    .prepare(
      `SELECT file_path, COUNT(*) AS count FROM symbol_refs
       WHERE project_id = ? AND name = ?
       GROUP BY file_path
       ORDER BY count DESC
       LIMIT ?`,
    )
    .all(projectId, name, limit) as Array<{ file_path: string; count: number }>;
}
