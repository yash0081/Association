import path from "node:path";

/** Grammar ids available via tree-sitter-wasms. */
export type GrammarId =
  | "typescript"
  | "tsx"
  | "javascript"
  | "python"
  | "go"
  | "rust"
  | "java"
  | "c"
  | "cpp"
  | "c_sharp"
  | "ruby"
  | "php"
  | "kotlin"
  | "swift"
  | "scala"
  | "lua"
  | "bash";

const EXT: Record<string, GrammarId> = {
  ts: "typescript",
  tsx: "tsx",
  js: "javascript",
  jsx: "javascript",
  mjs: "javascript",
  cjs: "javascript",
  py: "python",
  pyi: "python",
  go: "go",
  rs: "rust",
  java: "java",
  c: "c",
  h: "c",
  cc: "cpp",
  cpp: "cpp",
  cxx: "cpp",
  hpp: "cpp",
  cs: "c_sharp",
  rb: "ruby",
  php: "php",
  kt: "kotlin",
  kts: "kotlin",
  swift: "swift",
  scala: "scala",
  sc: "scala",
  lua: "lua",
  sh: "bash",
  bash: "bash",
};

/** Languages that have a tags.scm pack in packages/analyze/queries. */
export const TAGS_PACK: Partial<Record<GrammarId, string>> = {
  typescript: "typescript-tags.scm",
  tsx: "typescript-tags.scm",
  javascript: "javascript-tags.scm",
  python: "python-tags.scm",
  go: "go-tags.scm",
  rust: "rust-tags.scm",
  java: "java-tags.scm",
};

export function grammarForPath(filePath: string): GrammarId | null {
  const ext = path.extname(filePath).slice(1).toLowerCase();
  return EXT[ext] ?? null;
}

const CONFIG_EXTS = new Set([
  "json",
  "jsonc",
  "yaml",
  "yml",
  "toml",
  "ini",
  "env",
  "lock",
]);
const DOCS_EXTS = new Set(["md", "mdx", "rst", "txt", "adoc"]);
const GENERATED_HINTS = [/\/dist\//, /\/build\//, /\.generated\./, /\.min\./];

export function fileClass(
  filePath: string,
): "code" | "config" | "docs" | "generated" {
  const norm = filePath.replace(/\\/g, "/");
  if (GENERATED_HINTS.some((r) => r.test(norm))) return "generated";
  const ext = path.extname(filePath).slice(1).toLowerCase();
  if (DOCS_EXTS.has(ext)) return "docs";
  if (CONFIG_EXTS.has(ext) || path.basename(filePath) === "package-lock.json") {
    return "config";
  }
  return "code";
}
