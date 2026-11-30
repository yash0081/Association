export { dataDir, dbPath, stagingRoot, sessionStagingDir } from "./paths.js";
export { openDb } from "./db.js";
export {
  GitError,
  runGit,
  isGitRepo,
  repoRoot,
  discoverRepo,
  resolveBase,
  initRepo,
  currentBranch,
  headSha,
  hasCommits,
} from "./git.js";
export {
  listProjects,
  getProject,
  getProjectByRoot,
  addProject,
  addProjectWithSubmodules,
  refreshProjectDocs,
} from "./projects.js";
export {
  listSessions,
  getSession,
  getOpenSession,
  startIndexSession,
  sealIndexSession,
} from "./sessions.js";
export { diffSession, diffProject } from "./diff.js";
export { EMPTY_TREE_OID } from "./types.js";
export type * from "./types.js";
