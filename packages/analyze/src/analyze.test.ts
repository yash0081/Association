import { describe, it, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  addProject,
  getOpenSession,
  openDb,
  runGit,
  sealIndexSession,
  startIndexSession,
} from "@associations/core";
import { analyzeProject } from "./run.js";
import { parseFileText, initParser } from "./parser.js";
import { mapRangesToDecls, declarationSpans } from "./enclose.js";

function mkTmp(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), "assoc-analyze-"));
}

describe("analyze", () => {
  it("tags.scm maps multi-decl range to multiple blocks", async () => {
    await initParser();
    const src = `
export function alpha() { return 1; }
export function beta() { return 2; }
export class Gamma { run() { return alpha(); } }
`.trim();
    const facts = await parseFileText("sample.ts", src);
    assert.ok(facts.definitions.length >= 3);
    const decls = declarationSpans(facts);
    const mapped = mapRangesToDecls(decls, [{ start: 1, end: 4 }]);
    assert.ok(
      mapped.length >= 2,
      `expected multiple decls, got ${mapped.length}`,
    );
  });

  it("analyze: diff blocks + cache hit on second run", async () => {
    const root = mkTmp();
    after(() => fs.rmSync(root, { recursive: true, force: true }));
    const dbFile = path.join(root, "t.db");

    runGit(root, ["init"]);
    runGit(root, ["config", "user.email", "t@example.com"]);
    runGit(root, ["config", "user.name", "T"]);
    fs.writeFileSync(
      path.join(root, "mod.ts"),
      "export function helper(n: number) { return n; }\nexport function main() { return helper(1); }\n",
    );
    runGit(root, ["add", "mod.ts"]);
    runGit(root, ["commit", "-m", "base"]);
    runGit(root, ["branch", "-M", "main"]);
    runGit(root, ["checkout", "-b", "feature"]);
    fs.writeFileSync(
      path.join(root, "mod.ts"),
      "export function helper(n: number) { return n; }\nexport function main() { return helper(2); }\n",
    );

    const db = openDb(dbFile);
    const { project } = addProject(db, root);
    startIndexSession(db, project.id);

    const r1 = await analyzeProject(db, project.id);
    assert.ok(r1.diff_blocks >= 1, "expected at least one diff block");

    const r2 = await analyzeProject(db, project.id);
    assert.ok(r2.cache_hits >= 1, "second analyze should hit content-hash cache");

    // rename → moved/modified blocks still produced
    runGit(root, ["mv", "mod.ts", "renamed.ts"]);
    fs.writeFileSync(
      path.join(root, "renamed.ts"),
      "export function helper(n: number) { return n; }\nexport function main() { return helper(3); }\n",
    );
    const open = getOpenSession(db, project.id)!;
    sealIndexSession(db, open.id);
    startIndexSession(db, project.id);
    const r3 = await analyzeProject(db, project.id);
    assert.ok(r3.diff_blocks >= 1);
  });
});
