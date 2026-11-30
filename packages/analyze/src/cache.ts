import type Database from "better-sqlite3";
import type { FileFacts } from "./types.js";

export function getCachedFacts(
  db: Database.Database,
  contentSha: string,
): FileFacts | null {
  const row = db
    .prepare(
      `SELECT facts_json FROM file_parse_cache WHERE content_sha = ?`,
    )
    .get(contentSha) as { facts_json: string } | undefined;
  if (!row) return null;
  try {
    return JSON.parse(row.facts_json) as FileFacts;
  } catch {
    return null;
  }
}

export function putCachedFacts(
  db: Database.Database,
  facts: FileFacts,
): void {
  db.prepare(
    `INSERT INTO file_parse_cache (content_sha, language, facts_json, parsed_at)
     VALUES (?, ?, ?, ?)
     ON CONFLICT(content_sha) DO UPDATE SET
       facts_json = excluded.facts_json,
       language = excluded.language,
       parsed_at = excluded.parsed_at`,
  ).run(
    facts.content_sha,
    facts.language,
    JSON.stringify(facts),
    new Date().toISOString(),
  );
}
