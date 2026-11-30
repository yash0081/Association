import os from "node:os";
import path from "node:path";

/** App data root — private staging + SQLite live here, not in the user's repo. */
export function dataDir(): string {
  const home = os.homedir();
  switch (process.platform) {
    case "darwin":
      return path.join(home, "Library", "Application Support", "Associations");
    case "win32":
      return path.join(
        process.env.APPDATA || path.join(home, "AppData", "Roaming"),
        "Associations",
      );
    default:
      return path.join(home, ".local", "share", "associations");
  }
}

export function dbPath(): string {
  return path.join(dataDir(), "associations.db");
}

export function stagingRoot(): string {
  return path.join(dataDir(), "staging");
}

export function sessionStagingDir(sessionId: string): string {
  return path.join(stagingRoot(), sessionId);
}
