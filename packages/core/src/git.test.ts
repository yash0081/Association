import { describe, it, before, after } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { openDb } from "./db.js";
import { runGit, resolveBase, hasCommits } from "./git.js";
import { addProject } from "./projects.js";
import { startIndexSession, sealIndexSession } from "./sessions.js";
import { diffProject } from "./diff.js";

function mkTmp(): string {
  return fs.mkdtempSync(path.join(os.tmpdir(), "assoc-git-"));
}

describe("git project pin + diff", () => {
  let root: string;
  let dbFile: string;

  before(() => {
    root = mkTmp();
    dbFile = path.join(root, "test.db");
    runGit(root, ["init"]);
    runGit(root, ["config", "user.email", "test@example.com"]);
    runGit(root, ["config", "user.name", "Test"]);
  });

  after(() => {
    fs.rmSync(root, { recursive: true, force: true });
  });

  it("empty repo resolves to empty tree base", () => {
    assert.equal(hasCommits(root), false);
    const base = resolveBase(root);
    assert.equal(base.base_kind, "empty");
    assert.equal(base.base_sha, null);
  });

  it("pins branch-off and diffs working tree changes", () => {
    fs.writeFileSync(path.join(root, "a.txt"), "one\n");
    runGit(root, ["add", "a.txt"]);
    runGit(root, ["commit", "-m", "initial"]);
    runGit(root, ["branch", "-M", "main"]);

    runGit(root, ["checkout", "-b", "feature"]);
    fs.writeFileSync(path.join(root, "a.txt"), "one\ntwo\n");
    fs.writeFileSync(path.join(root, "b.txt"), "new\n");

    const base = resolveBase(root);
    assert.equal(base.base_kind, "commit");
    assert.ok(base.base_sha);

    const db = openDb(dbFile);
    const { project } = addProject(db, root);
    const { session, resolve } = startIndexSession(db, project.id);
    assert.equal(session.base_kind, "commit");
    assert.equal(session.base_sha, resolve.base_sha);
    assert.ok(fs.existsSync(path.join(session.staging_path, "PIN.json")));
    assert.ok(fs.existsSync(path.join(session.staging_path, "base", "a.txt")));

    const diff = diffProject(db, project.id);
    const paths = diff.files.map((f) => f.path).sort();
    assert.ok(paths.includes("a.txt"));
    assert.ok(paths.includes("b.txt"));

    sealIndexSession(db, session.id);
    assert.equal(sealIndexSession(db, session.id).status, "sealed");
  });
});
