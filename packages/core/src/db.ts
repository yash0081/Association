import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { dbPath, dataDir } from "./paths.js";

const SCHEMA = `
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS projects (
  id TEXT PRIMARY KEY,
  root_path TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  parent_project_id TEXT REFERENCES projects(id),
  is_submodule INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  notes TEXT
);

CREATE TABLE IF NOT EXISTS index_sessions (
  id TEXT PRIMARY KEY,
  project_id TEXT NOT NULL REFERENCES projects(id),
  branch TEXT NOT NULL,
  base_kind TEXT NOT NULL,
  base_sha TEXT,
  upstream_ref TEXT,
  staging_path TEXT NOT NULL,
  status TEXT NOT NULL,
  started_at TEXT NOT NULL,
  sealed_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_project
  ON index_sessions(project_id, status);

CREATE TABLE IF NOT EXISTS file_parse_cache (
  content_sha TEXT PRIMARY KEY,
  language TEXT,
  facts_json TEXT NOT NULL,
  parsed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
  id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  file_path TEXT NOT NULL,
  old_path TEXT,
  name_path TEXT NOT NULL,
  overload_n INTEGER NOT NULL DEFAULT 0,
  kind TEXT NOT NULL,
  status TEXT NOT NULL,
  start_line INTEGER NOT NULL,
  end_line INTEGER NOT NULL,
  side TEXT NOT NULL,
  content_sha TEXT NOT NULL,
  is_diffed INTEGER NOT NULL DEFAULT 1,
  PRIMARY KEY (session_id, id)
);

CREATE TABLE IF NOT EXISTS file_meta (
  session_id TEXT NOT NULL,
  file_path TEXT NOT NULL,
  imports_json TEXT NOT NULL,
  exports_json TEXT NOT NULL,
  PRIMARY KEY (session_id, file_path)
);

CREATE TABLE IF NOT EXISTS symbols (
  project_id TEXT NOT NULL,
  name TEXT NOT NULL,
  file_path TEXT NOT NULL,
  block_id TEXT,
  kind TEXT,
  start_line INTEGER,
  end_line INTEGER
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(project_id, name);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(project_id, file_path);

CREATE TABLE IF NOT EXISTS symbol_refs (
  project_id TEXT NOT NULL,
  name TEXT NOT NULL,
  file_path TEXT NOT NULL,
  block_id TEXT,
  line INTEGER
);
CREATE INDEX IF NOT EXISTS idx_refs_name ON symbol_refs(project_id, name);

CREATE TABLE IF NOT EXISTS edges (
  session_id TEXT NOT NULL,
  from_block TEXT NOT NULL,
  to_block TEXT NOT NULL,
  kind TEXT NOT NULL,
  resolution TEXT NOT NULL,
  strength REAL NOT NULL,
  name TEXT
);

CREATE TABLE IF NOT EXISTS context_links (
  session_id TEXT NOT NULL,
  diff_block_id TEXT NOT NULL,
  context_block_id TEXT NOT NULL,
  direction TEXT NOT NULL,
  strength REAL NOT NULL,
  edge_kind TEXT NOT NULL
);
`;

export function openDb(filePath: string = dbPath()): Database.Database {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.mkdirSync(dataDir(), { recursive: true });
  const db = new Database(filePath);
  db.pragma("journal_mode = WAL");
  db.exec(SCHEMA);
  return db;
}
