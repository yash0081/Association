import fs from "node:fs";
import path from "node:path";
import { runGit, type IndexSession } from "@associations/core";

export function readWorktreeFile(root: string, rel: string): string | null {
  const abs = path.join(root, rel);
  if (!fs.existsSync(abs) || !fs.statSync(abs).isFile()) return null;
  return fs.readFileSync(abs, "utf8");
}

export function readBaseFile(
  root: string,
  session: IndexSession,
  rel: string,
): string | null {
  const staged = path.join(session.staging_path, "base", rel);
  if (fs.existsSync(staged) && fs.statSync(staged).isFile()) {
    return fs.readFileSync(staged, "utf8");
  }
  if (!session.base_sha) return null;
  const r = runGit(root, ["show", `${session.base_sha}:${rel}`], {
    allowFail: true,
  });
  if (r.status !== 0) return null;
  return r.stdout;
}

export function listCodeFiles(root: string): string[] {
  const r = runGit(
    root,
    ["ls-files", "*.ts", "*.tsx", "*.js", "*.jsx", "*.py", "*.go", "*.rs", "*.java"],
    { allowFail: true },
  );
  if (r.status !== 0 || !r.stdout.trim()) return [];
  return r.stdout.split("\n").map((s) => s.trim()).filter(Boolean);
}
