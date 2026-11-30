/** Git empty-tree OID — baseline when a repo has no commits. */
export const EMPTY_TREE_OID = "4b825dc642cb6eb9a060e54bf8d6927f25f1f041";

export type BaseKind = "commit" | "empty" | "unrelated";

export interface Project {
  id: string;
  /** Absolute path to the git worktree root. */
  root_path: string;
  name: string;
  /** Parent project id when this repo is a submodule/subrepo. */
  parent_project_id: string | null;
  /** True when discovered via .gitmodules of a parent. */
  is_submodule: boolean;
  created_at: string;
  updated_at: string;
  notes: string | null;
}

export interface IndexSession {
  id: string;
  project_id: string;
  /** Branch checked out when the session started. */
  branch: string;
  base_kind: BaseKind;
  /** Pinned commit SHA, or null when base_kind is empty. */
  base_sha: string | null;
  /** Upstream / fork-point ref used to compute merge-base, if any. */
  upstream_ref: string | null;
  /** Absolute path to private staging snapshot for this session. */
  staging_path: string;
  status: "open" | "sealed";
  started_at: string;
  sealed_at: string | null;
}

export interface FileDiff {
  path: string;
  status: "added" | "modified" | "deleted" | "renamed" | "copied" | "typechange" | "unknown";
  old_path: string | null;
  additions: number;
  deletions: number;
}

export interface DiffResult {
  session_id: string;
  project_id: string;
  base_kind: BaseKind;
  base_sha: string | null;
  head_sha: string | null;
  branch: string;
  files: FileDiff[];
  generated_at: string;
}

export interface DiscoverResult {
  root_path: string;
  name: string;
  head_sha: string | null;
  branch: string | null;
  has_commits: boolean;
  is_bare: boolean;
  remotes: string[];
  submodules: Array<{ path: string; url: string | null }>;
}

export interface ResolveBaseResult {
  base_kind: BaseKind;
  base_sha: string | null;
  upstream_ref: string | null;
  reason: string;
}
