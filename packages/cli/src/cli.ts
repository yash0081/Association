#!/usr/bin/env npx tsx
/**
 * Associations CLI — git project pin/diff + analyze (blocks/context).
 */
import {
  addProject,
  addProjectWithSubmodules,
  dbPath,
  dataDir,
  diffProject,
  getOpenSession,
  getProject,
  listProjects,
  listSessions,
  openDb,
  refreshProjectDocs,
  sealIndexSession,
  startIndexSession,
} from "@associations/core";
import { analyzeProject, getAnalyzeSummary } from "@associations/analyze";

function usage(): never {
  console.log(`Usage:
  assoc projects list
  assoc projects add [path] [--init] [--with-submodules]
  assoc projects refresh <projectId>
  assoc start <projectId> [--force-empty] [--base <sha>]
  assoc seal <sessionId>
  assoc status [projectId]
  assoc diff <projectId> [--session <id>]
  assoc analyze <projectId> [--full-index]
  assoc blocks <projectId>

Data: ${dataDir()}
DB:   ${dbPath()}
`);
  process.exit(1);
}

function flag(args: string[], name: string): boolean {
  return args.includes(name);
}

function opt(args: string[], name: string): string | undefined {
  const i = args.indexOf(name);
  if (i < 0) return undefined;
  return args[i + 1];
}

function firstPositional(args: string[]): string | undefined {
  for (let i = 0; i < args.length; i++) {
    const a = args[i]!;
    if (a.startsWith("-")) {
      if (a === "--base" || a === "--session") i += 1;
      continue;
    }
    return a;
  }
  return undefined;
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  if (argv.length === 0) usage();

  const db = openDb();
  const [cmd, ...rest] = argv;

  if (cmd === "projects") {
    const sub = rest[0];
    if (sub === "list") {
      console.log(JSON.stringify({ projects: listProjects(db) }, null, 2));
      return;
    }
    if (sub === "add") {
      const after = rest.slice(1);
      const dirPath = firstPositional(after) ?? process.cwd();
      const initIfMissing = flag(after, "--init");
      if (flag(after, "--with-submodules")) {
        console.log(
          JSON.stringify(
            addProjectWithSubmodules(db, dirPath, { initIfMissing }),
            null,
            2,
          ),
        );
      } else {
        console.log(
          JSON.stringify(addProject(db, dirPath, { initIfMissing }), null, 2),
        );
      }
      return;
    }
    if (sub === "refresh") {
      const id = rest[1];
      if (!id) usage();
      console.log(JSON.stringify(refreshProjectDocs(db, id), null, 2));
      return;
    }
    usage();
  }

  if (cmd === "start") {
    const projectId = firstPositional(rest);
    if (!projectId) usage();
    console.log(
      JSON.stringify(
        startIndexSession(db, projectId, {
          forceEmptyOnUnrelated: flag(rest, "--force-empty"),
          baseSha: opt(rest, "--base"),
        }),
        null,
        2,
      ),
    );
    return;
  }

  if (cmd === "seal") {
    const sessionId = firstPositional(rest);
    if (!sessionId) usage();
    console.log(
      JSON.stringify({ session: sealIndexSession(db, sessionId) }, null, 2),
    );
    return;
  }

  if (cmd === "status") {
    const projectId = firstPositional(rest);
    if (projectId) {
      console.log(
        JSON.stringify(
          {
            project: getProject(db, projectId),
            sessions: listSessions(db, projectId),
          },
          null,
          2,
        ),
      );
    } else {
      console.log(
        JSON.stringify(
          { projects: listProjects(db), sessions: listSessions(db) },
          null,
          2,
        ),
      );
    }
    return;
  }

  if (cmd === "diff") {
    const projectId = firstPositional(rest);
    if (!projectId) usage();
    console.log(
      JSON.stringify(
        diffProject(db, projectId, opt(rest, "--session")),
        null,
        2,
      ),
    );
    return;
  }

  if (cmd === "analyze") {
    const projectId = firstPositional(rest);
    if (!projectId) usage();
    const result = await analyzeProject(db, projectId, {
      fullIndex: flag(rest, "--full-index"),
    });
    console.log(JSON.stringify(result, null, 2));
    return;
  }

  if (cmd === "blocks") {
    const projectId = firstPositional(rest);
    if (!projectId) usage();
    const open = getOpenSession(db, projectId);
    if (!open) throw new Error(`no open session for ${projectId}`);
    console.log(JSON.stringify(getAnalyzeSummary(db, open.id), null, 2));
    return;
  }

  usage();
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : err);
  process.exit(1);
});
