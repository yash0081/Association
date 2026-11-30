import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import type Database from "better-sqlite3";
import {
  currentBranch,
  hasCommits,
  resolveBase,
  snapshotBaseTree,
} from "./git.js";
import { sessionStagingDir } from "./paths.js";
import { getProject } from "./projects.js";
import type { BaseKind, IndexSession, ResolveBaseResult } from "./types.js";

function rowToSession(row: Record<string, unknown>): IndexSession {
  return {
    id: String(row.id),
    project_id: String(row.project_id),
    branch: String(row.branch),
    base_kind: row.base_kind as BaseKind,
    base_sha: (row.base_sha as string | null) ?? null,
    upstream_ref: (row.upstream_ref as string | null) ?? null,
    staging_path: String(row.staging_path),
    status: row.status as "open" | "sealed",
    started_at: String(row.started_at),
    sealed_at: (row.sealed_at as string | null) ?? null,
  };
}

export function listSessions(
  db: Database.Database,
  projectId?: string,
): IndexSession[] {
  if (projectId) {
    return db
      .prepare(
        `SELECT * FROM index_sessions WHERE project_id = ? ORDER BY started_at DESC`,
      )
      .all(projectId)
      .map((r) => rowToSession(r as Record<string, unknown>));
  }
  return db
    .prepare(`SELECT * FROM index_sessions ORDER BY started_at DESC`)
    .all()
    .map((r) => rowToSession(r as Record<string, unknown>));
}

export function getSession(
  db: Database.Database,
  sessionId: string,
): IndexSession | null {
  const row = db
    .prepare(`SELECT * FROM index_sessions WHERE id = ?`)
    .get(sessionId) as Record<string, unknown> | undefined;
  return row ? rowToSession(row) : null;
}

export function getOpenSession(
  db: Database.Database,
  projectId: string,
): IndexSession | null {
  const row = db
    .prepare(
      `SELECT * FROM index_sessions WHERE project_id = ? AND status = 'open'
       ORDER BY started_at DESC LIMIT 1`,
    )
    .get(projectId) as Record<string, unknown> | undefined;
  return row ? rowToSession(row) : null;
}

function writePinManifest(
  stagingPath: string,
  payload: Record<string, unknown>,
): void {
  fs.mkdirSync(stagingPath, { recursive: true });
  fs.writeFileSync(
    path.join(stagingPath, "PIN.json"),
    JSON.stringify(payload, null, 2),
    "utf8",
  );
}

/**
 * Start an indexing session for a project:
 * - resolve branch-off / empty / unrelated base
 * - pin base SHA in SQLite
 * - snapshot base tree into private staging under Application Support
 */
export function startIndexSession(
  db: Database.Database,
  projectId: string,
  opts?: {
    /** If base is unrelated, force empty-tree baseline instead of failing. */
    forceEmptyOnUnrelated?: boolean;
    /** Explicit base SHA override. */
    baseSha?: string;
  },
): { session: IndexSession; resolve: ResolveBaseResult } {
  const project = getProject(db, projectId);
  if (!project) throw new Error(`unknown project ${projectId}`);

  const existing = getOpenSession(db, projectId);
  if (existing) {
    throw new Error(
      `project already has open session ${existing.id}; seal it first`,
    );
  }

  const cwd = project.root_path;
  const branch = currentBranch(cwd) ?? "HEAD";
  let resolve: ResolveBaseResult = resolveBase(cwd);

  if (opts?.baseSha) {
    resolve = {
      base_kind: "commit",
      base_sha: opts.baseSha,
      upstream_ref: resolve.upstream_ref,
      reason: `explicit base override ${opts.baseSha}`,
    };
  } else if (
    resolve.base_kind === "unrelated" &&
    opts?.forceEmptyOnUnrelated
  ) {
    resolve = {
      base_kind: "empty",
      base_sha: null,
      upstream_ref: resolve.upstream_ref,
      reason: `${resolve.reason}; forced empty tree`,
    };
  } else if (resolve.base_kind === "unrelated") {
    throw new Error(
      `${resolve.reason}. Re-run with --force-empty to use the empty tree, or pass --base <sha>.`,
    );
  }

  // Repo exists with no commits → empty tree (already handled by resolveBase).
  if (!hasCommits(cwd) && resolve.base_kind !== "empty") {
    resolve = {
      base_kind: "empty",
      base_sha: null,
      upstream_ref: null,
      reason: "no commits; empty tree",
    };
  }

  const id = createHash("sha1")
    .update(`${projectId}:${branch}:${Date.now()}:${randomBytes(4).toString("hex")}`)
    .digest("hex")
    .slice(0, 16);
  const stagingPath = sessionStagingDir(id);
  const baseDir = path.join(stagingPath, "base");
  snapshotBaseTree(cwd, resolve.base_sha, baseDir);
  writePinManifest(stagingPath, {
    session_id: id,
    project_id: projectId,
    root_path: cwd,
    branch,
    base_kind: resolve.base_kind,
    base_sha: resolve.base_sha,
    upstream_ref: resolve.upstream_ref,
    reason: resolve.reason,
    pinned_at: new Date().toISOString(),
  });

  const now = new Date().toISOString();
  db.prepare(
    `INSERT INTO index_sessions
     (id, project_id, branch, base_kind, base_sha, upstream_ref, staging_path, status, started_at, sealed_at)
     VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, NULL)`,
  ).run(
    id,
    projectId,
    branch,
    resolve.base_kind,
    resolve.base_sha,
    resolve.upstream_ref,
    stagingPath,
    now,
  );

  return { session: getSession(db, id)!, resolve };
}

export function sealIndexSession(
  db: Database.Database,
  sessionId: string,
): IndexSession {
  const session = getSession(db, sessionId);
  if (!session) throw new Error(`unknown session ${sessionId}`);
  if (session.status === "sealed") return session;
  const now = new Date().toISOString();
  db.prepare(
    `UPDATE index_sessions SET status = 'sealed', sealed_at = ? WHERE id = ?`,
  ).run(now, sessionId);
  return getSession(db, sessionId)!;
}
