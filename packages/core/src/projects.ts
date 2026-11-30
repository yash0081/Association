import { createHash } from "node:crypto";
import path from "node:path";
import type Database from "better-sqlite3";
import {
  discoverRepo,
  initRepo,
  isGitRepo,
  repoRoot,
} from "./git.js";
import type { DiscoverResult, Project } from "./types.js";

function projectIdForRoot(rootPath: string): string {
  return createHash("sha1").update(path.resolve(rootPath)).digest("hex").slice(0, 16);
}

function rowToProject(row: Record<string, unknown>): Project {
  return {
    id: String(row.id),
    root_path: String(row.root_path),
    name: String(row.name),
    parent_project_id: (row.parent_project_id as string | null) ?? null,
    is_submodule: Boolean(row.is_submodule),
    created_at: String(row.created_at),
    updated_at: String(row.updated_at),
    notes: (row.notes as string | null) ?? null,
  };
}

export function listProjects(db: Database.Database): Project[] {
  return db
    .prepare(`SELECT * FROM projects ORDER BY name COLLATE NOCASE`)
    .all()
    .map((r) => rowToProject(r as Record<string, unknown>));
}

export function getProject(db: Database.Database, id: string): Project | null {
  const row = db.prepare(`SELECT * FROM projects WHERE id = ?`).get(id) as
    | Record<string, unknown>
    | undefined;
  return row ? rowToProject(row) : null;
}

export function getProjectByRoot(
  db: Database.Database,
  rootPath: string,
): Project | null {
  const row = db
    .prepare(`SELECT * FROM projects WHERE root_path = ?`)
    .get(path.resolve(rootPath)) as Record<string, unknown> | undefined;
  return row ? rowToProject(row) : null;
}

export function upsertProject(
  db: Database.Database,
  input: {
    root_path: string;
    name?: string;
    parent_project_id?: string | null;
    is_submodule?: boolean;
    notes?: string | null;
  },
): Project {
  const root = path.resolve(input.root_path);
  const now = new Date().toISOString();
  const existing = getProjectByRoot(db, root);
  if (existing) {
    db.prepare(
      `UPDATE projects SET name = ?, parent_project_id = ?, is_submodule = ?,
       notes = COALESCE(?, notes), updated_at = ? WHERE id = ?`,
    ).run(
      input.name ?? existing.name,
      input.parent_project_id !== undefined
        ? input.parent_project_id
        : existing.parent_project_id,
      (input.is_submodule ?? existing.is_submodule) ? 1 : 0,
      input.notes ?? null,
      now,
      existing.id,
    );
    return getProject(db, existing.id)!;
  }
  const id = projectIdForRoot(root);
  db.prepare(
    `INSERT INTO projects (id, root_path, name, parent_project_id, is_submodule, created_at, updated_at, notes)
     VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    id,
    root,
    input.name ?? path.basename(root),
    input.parent_project_id ?? null,
    input.is_submodule ? 1 : 0,
    now,
    now,
    input.notes ?? null,
  );
  return getProject(db, id)!;
}

/**
 * Register a directory as a project. Discovers git root.
 * Set initIfMissing to run `git init` (explicit user request only).
 */
export function addProject(
  db: Database.Database,
  dir: string,
  opts?: {
    initIfMissing?: boolean;
    parent_project_id?: string | null;
    is_submodule?: boolean;
    notes?: string | null;
  },
): { project: Project; discover: DiscoverResult } {
  const abs = path.resolve(dir);
  if (!isGitRepo(abs)) {
    if (!opts?.initIfMissing) {
      throw new Error(
        `${abs} is not a git repository. Pass --init to create one (git init).`,
      );
    }
    initRepo(abs);
  }
  const root = repoRoot(abs);
  const discover = discoverRepo(root);
  const project = upsertProject(db, {
    root_path: root,
    name: discover.name,
    parent_project_id: opts?.parent_project_id ?? null,
    is_submodule: opts?.is_submodule ?? false,
    notes: opts?.notes ?? null,
  });
  return { project, discover };
}

/** Register parent + submodule children, linking parent_project_id. */
export function addProjectWithSubmodules(
  db: Database.Database,
  dir: string,
  opts?: { initIfMissing?: boolean },
): { project: Project; children: Project[]; discover: DiscoverResult } {
  const { project, discover } = addProject(db, dir, opts);
  const children: Project[] = [];
  for (const sub of discover.submodules) {
    const subPath = path.join(project.root_path, sub.path);
    if (!isGitRepo(subPath)) continue;
    const child = addProject(db, subPath, {
      parent_project_id: project.id,
      is_submodule: true,
      notes: sub.url ? `submodule url=${sub.url}` : "submodule",
    });
    children.push(child.project);
  }
  // refresh parent notes with submodule summary
  upsertProject(db, {
    root_path: project.root_path,
    notes:
      discover.submodules.length > 0
        ? `submodules: ${discover.submodules.map((s) => s.path).join(", ")}`
        : project.notes,
  });
  return { project: getProject(db, project.id)!, children, discover };
}

export function refreshProjectDocs(
  db: Database.Database,
  projectId: string,
): { project: Project; discover: DiscoverResult } {
  const project = getProject(db, projectId);
  if (!project) throw new Error(`unknown project ${projectId}`);
  const discover = discoverRepo(project.root_path);
  const updated = upsertProject(db, {
    root_path: project.root_path,
    name: discover.name,
    notes:
      [
        discover.branch ? `branch=${discover.branch}` : null,
        discover.head_sha ? `head=${discover.head_sha.slice(0, 12)}` : "head=empty",
        discover.remotes.length ? `remotes=${discover.remotes.join(",")}` : null,
        discover.submodules.length
          ? `submodules=${discover.submodules.map((s) => s.path).join(",")}`
          : null,
      ]
        .filter(Boolean)
        .join("; ") || null,
  });
  return { project: updated, discover };
}
