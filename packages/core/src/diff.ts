import type Database from "better-sqlite3";
import { currentBranch, diffNameStatus, headSha, numstat } from "./git.js";
import { getProject } from "./projects.js";
import { getOpenSession, getSession } from "./sessions.js";
import type { DiffResult, FileDiff, IndexSession } from "./types.js";

function mapStatus(code: string): FileDiff["status"] {
  switch (code) {
    case "A":
      return "added";
    case "M":
      return "modified";
    case "D":
      return "deleted";
    case "R":
      return "renamed";
    case "C":
      return "copied";
    case "T":
      return "typechange";
    default:
      return "unknown";
  }
}

export function diffSession(
  db: Database.Database,
  session: IndexSession,
): DiffResult {
  const project = getProject(db, session.project_id);
  if (!project) throw new Error(`missing project ${session.project_id}`);

  const cwd = project.root_path;
  const entries = diffNameStatus(cwd, session.base_sha);
  const files: FileDiff[] = entries.map((e) => {
    const stats = numstat(cwd, session.base_sha, e.path);
    return {
      path: e.path,
      status: mapStatus(e.status),
      old_path: e.old_path,
      additions: stats.additions,
      deletions: stats.deletions,
    };
  });

  return {
    session_id: session.id,
    project_id: session.project_id,
    base_kind: session.base_kind,
    base_sha: session.base_sha,
    head_sha: headSha(cwd),
    branch: currentBranch(cwd) ?? session.branch,
    files,
    generated_at: new Date().toISOString(),
  };
}

export function diffProject(
  db: Database.Database,
  projectId: string,
  sessionId?: string,
): DiffResult {
  const session = sessionId
    ? getSession(db, sessionId)
    : getOpenSession(db, projectId);
  if (!session) {
    throw new Error(
      sessionId
        ? `unknown session ${sessionId}`
        : `no open session for project ${projectId}; run start first`,
    );
  }
  return diffSession(db, session);
}
