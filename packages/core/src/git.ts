import { spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { EMPTY_TREE_OID, type DiscoverResult, type ResolveBaseResult } from "./types.js";

export class GitError extends Error {
  constructor(
    message: string,
    readonly stderr: string,
    readonly code: number | null,
  ) {
    super(message);
    this.name = "GitError";
  }
}

export function runGit(
  cwd: string,
  args: string[],
  opts?: { allowFail?: boolean },
): { stdout: string; stderr: string; status: number } {
  const result = spawnSync("git", args, {
    cwd,
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  const stdout = result.stdout ?? "";
  const stderr = result.stderr ?? "";
  const status = result.status ?? 1;
  if (!opts?.allowFail && status !== 0) {
    throw new GitError(
      `git ${args.join(" ")} failed in ${cwd}`,
      stderr.trim(),
      status,
    );
  }
  return { stdout: stdout.replace(/\n$/, ""), stderr, status };
}

export function isGitRepo(dir: string): boolean {
  const r = runGit(dir, ["rev-parse", "--is-inside-work-tree"], {
    allowFail: true,
  });
  return r.status === 0 && r.stdout.trim() === "true";
}

export function repoRoot(dir: string): string {
  const r = runGit(dir, ["rev-parse", "--show-toplevel"]);
  return path.resolve(r.stdout.trim());
}

export function currentBranch(cwd: string): string | null {
  const r = runGit(cwd, ["rev-parse", "--abbrev-ref", "HEAD"], {
    allowFail: true,
  });
  if (r.status !== 0) return null;
  const b = r.stdout.trim();
  return b === "HEAD" ? null : b;
}

export function headSha(cwd: string): string | null {
  const r = runGit(cwd, ["rev-parse", "HEAD"], { allowFail: true });
  if (r.status !== 0) return null;
  return r.stdout.trim() || null;
}

export function hasCommits(cwd: string): boolean {
  const r = runGit(cwd, ["rev-parse", "--verify", "HEAD"], { allowFail: true });
  return r.status === 0;
}

export function listRemotes(cwd: string): string[] {
  const r = runGit(cwd, ["remote"], { allowFail: true });
  if (r.status !== 0 || !r.stdout.trim()) return [];
  return r.stdout.split("\n").map((s) => s.trim()).filter(Boolean);
}

export function listSubmodules(
  cwd: string,
): Array<{ path: string; url: string | null }> {
  const gitmodules = path.join(cwd, ".gitmodules");
  if (!fs.existsSync(gitmodules)) return [];
  const r = runGit(
    cwd,
    ["config", "--file", ".gitmodules", "--get-regexp", "^submodule\\..*\\.(path|url)$"],
    { allowFail: true },
  );
  if (r.status !== 0 || !r.stdout.trim()) return [];
  const byName = new Map<string, { path?: string; url?: string }>();
  for (const line of r.stdout.split("\n")) {
    const m = line.match(/^submodule\.(.+)\.(path|url)\s+(.+)$/);
    if (!m) continue;
    const [, name, key, value] = m;
    const entry = byName.get(name!) ?? {};
    if (key === "path") entry.path = value;
    else entry.url = value;
    byName.set(name!, entry);
  }
  return [...byName.values()]
    .filter((e): e is { path: string; url?: string } => Boolean(e.path))
    .map((e) => ({ path: e.path, url: e.url ?? null }));
}

/** Default branch guess: origin/HEAD → main → master → first local branch. */
export function defaultBranchRef(cwd: string): string | null {
  const originHead = runGit(cwd, ["symbolic-ref", "refs/remotes/origin/HEAD"], {
    allowFail: true,
  });
  if (originHead.status === 0 && originHead.stdout.trim()) {
    return originHead.stdout.trim().replace(/^refs\/remotes\//, "");
  }
  for (const name of ["main", "master"]) {
    const local = runGit(cwd, ["rev-parse", "--verify", name], { allowFail: true });
    if (local.status === 0) return name;
    const remote = runGit(cwd, ["rev-parse", "--verify", `origin/${name}`], {
      allowFail: true,
    });
    if (remote.status === 0) return `origin/${name}`;
  }
  const branches = runGit(cwd, ["branch", "--format=%(refname:short)"], {
    allowFail: true,
  });
  if (branches.status === 0 && branches.stdout.trim()) {
    return branches.stdout.split("\n")[0]?.trim() || null;
  }
  return null;
}

export function upstreamRef(cwd: string): string | null {
  const r = runGit(cwd, ["rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}"], {
    allowFail: true,
  });
  if (r.status !== 0 || !r.stdout.trim()) return null;
  return r.stdout.trim();
}

/**
 * Resolve the pin baseline for a feature branch.
 * - no commits → empty tree
 * - merge-base with upstream/default → commit pin
 * - unrelated histories / no merge-base → unrelated (caller may force empty)
 */
export function resolveBase(cwd: string): ResolveBaseResult {
  if (!hasCommits(cwd)) {
    return {
      base_kind: "empty",
      base_sha: null,
      upstream_ref: null,
      reason: "repository has no commits; baseline is the empty tree",
    };
  }

  const upstream = upstreamRef(cwd) ?? defaultBranchRef(cwd);
  if (!upstream) {
    const sha = headSha(cwd);
    return {
      base_kind: "commit",
      base_sha: sha,
      upstream_ref: null,
      reason: "no upstream/default branch; pinning current HEAD as base",
    };
  }

  const branch = currentBranch(cwd);
  // On the default branch itself: pin HEAD (last commit) as start of indexing window.
  const upstreamShort = upstream.replace(/^origin\//, "");
  if (branch && (branch === upstream || branch === upstreamShort)) {
    return {
      base_kind: "commit",
      base_sha: headSha(cwd),
      upstream_ref: upstream,
      reason: `on default branch ${branch}; pinning HEAD`,
    };
  }

  const mb = runGit(cwd, ["merge-base", "HEAD", upstream], { allowFail: true });
  if (mb.status !== 0 || !mb.stdout.trim()) {
    // Orphan / rewritten history with no @{upstream}: pin HEAD as the index start
    // rather than failing. Explicit upstream that does not merge → unrelated.
    if (!upstreamRef(cwd)) {
      return {
        base_kind: "commit",
        base_sha: headSha(cwd),
        upstream_ref: upstream,
        reason: `no merge-base with ${upstream} and no @{upstream}; pinning HEAD as index start`,
      };
    }
    return {
      base_kind: "unrelated",
      base_sha: null,
      upstream_ref: upstream,
      reason: `no merge-base with ${upstream}; branches appear unrelated`,
    };
  }

  return {
    base_kind: "commit",
    base_sha: mb.stdout.trim(),
    upstream_ref: upstream,
    reason: `branch-off point = merge-base(HEAD, ${upstream})`,
  };
}

export function discoverRepo(dir: string): DiscoverResult {
  const root = repoRoot(dir);
  const commits = hasCommits(root);
  return {
    root_path: root,
    name: path.basename(root),
    head_sha: commits ? headSha(root) : null,
    branch: currentBranch(root),
    has_commits: commits,
    is_bare: false,
    remotes: listRemotes(root),
    submodules: listSubmodules(root),
  };
}

/** git init only when explicitly requested. */
export function initRepo(dir: string): void {
  fs.mkdirSync(dir, { recursive: true });
  if (isGitRepo(dir)) {
    throw new GitError("already a git repository", "", 1);
  }
  runGit(dir, ["init"]);
}

/**
 * Materialize the pinned base tree into stagingDir/base via git archive.
 * Empty baseline creates an empty directory.
 */
export function snapshotBaseTree(
  cwd: string,
  baseSha: string | null,
  stagingBaseDir: string,
): void {
  fs.mkdirSync(stagingBaseDir, { recursive: true });
  // clear previous snapshot contents
  for (const ent of fs.readdirSync(stagingBaseDir)) {
    fs.rmSync(path.join(stagingBaseDir, ent), { recursive: true, force: true });
  }
  if (!baseSha) {
    // empty tree — leave directory empty
    return;
  }
  const archive = spawnSync(
    "git",
    ["archive", "--format=tar", baseSha],
    { cwd, encoding: "buffer", maxBuffer: 512 * 1024 * 1024 },
  );
  if (archive.status !== 0) {
    throw new GitError(
      `git archive ${baseSha} failed`,
      (archive.stderr ?? Buffer.alloc(0)).toString("utf8"),
      archive.status,
    );
  }
  const tar = spawnSync("tar", ["-xf", "-", "-C", stagingBaseDir], {
    input: archive.stdout as Buffer,
    maxBuffer: 512 * 1024 * 1024,
  });
  if (tar.status !== 0) {
    throw new GitError(
      "tar extract of git archive failed",
      (tar.stderr ?? Buffer.alloc(0)).toString("utf8"),
      tar.status,
    );
  }
}

export function diffNameStatus(
  cwd: string,
  baseSha: string | null,
): Array<{
  status: string;
  path: string;
  old_path: string | null;
}> {
  const base = baseSha ?? EMPTY_TREE_OID;
  // Ensure empty tree exists locally when needed
  if (!baseSha) {
    runGit(cwd, ["hash-object", "-t", "tree", "--stdin"], { allowFail: true });
    // empty tree is always known to git
  }
  const r = runGit(
    cwd,
    [
      "diff",
      "--name-status",
      "--find-renames",
      "--no-ext-diff",
      base,
      "HEAD",
    ],
    { allowFail: true },
  );
  // Also include unstaged/untracked relative to HEAD via working tree vs base:
  // Prefer base → working tree (includes uncommitted), which is what "on demand" means.
  const wt = runGit(
    cwd,
    [
      "diff",
      "--name-status",
      "--find-renames",
      "--no-ext-diff",
      base,
    ],
    { allowFail: true },
  );
  const untracked = runGit(
    cwd,
    ["ls-files", "--others", "--exclude-standard"],
    { allowFail: true },
  );

  const map = new Map<string, { status: string; path: string; old_path: string | null }>();

  const ingest = (text: string) => {
    for (const line of text.split("\n")) {
      if (!line.trim()) continue;
      const parts = line.split("\t");
      const code = parts[0] ?? "";
      if (code.startsWith("R") || code.startsWith("C")) {
        const oldPath = parts[1] ?? "";
        const newPath = parts[2] ?? oldPath;
        map.set(newPath, {
          status: code[0]!,
          path: newPath,
          old_path: oldPath,
        });
      } else {
        const p = parts[1] ?? "";
        if (!p) continue;
        map.set(p, { status: code[0] ?? "?", path: p, old_path: null });
      }
    }
  };

  if (wt.status === 0) ingest(wt.stdout);
  else if (r.status === 0) ingest(r.stdout);

  if (untracked.status === 0) {
    for (const p of untracked.stdout.split("\n")) {
      const pathName = p.trim();
      if (!pathName) continue;
      if (!map.has(pathName)) {
        map.set(pathName, { status: "A", path: pathName, old_path: null });
      }
    }
  }

  return [...map.values()].sort((a, b) => a.path.localeCompare(b.path));
}

export function numstat(
  cwd: string,
  baseSha: string | null,
  filePath: string,
): { additions: number; deletions: number } {
  const base = baseSha ?? EMPTY_TREE_OID;
  const r = runGit(
    cwd,
    ["diff", "--numstat", "--no-ext-diff", base, "--", filePath],
    { allowFail: true },
  );
  if (r.status !== 0 || !r.stdout.trim()) return { additions: 0, deletions: 0 };
  const line = r.stdout.split("\n")[0] ?? "";
  const [a, d] = line.split("\t");
  return {
    additions: a === "-" ? 0 : Number(a) || 0,
    deletions: d === "-" ? 0 : Number(d) || 0,
  };
}
