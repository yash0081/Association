import { createHash } from "node:crypto";

export function sha256(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

export function blockId(
  filePath: string,
  namePath: string,
  overloadN: number,
): string {
  return createHash("sha1")
    .update(`${filePath}\0${namePath}\0${overloadN}`)
    .digest("hex")
    .slice(0, 16);
}
