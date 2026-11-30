import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { Parser, Language, Query } from "web-tree-sitter";
import { grammarForPath, TAGS_PACK, type GrammarId } from "./lang.js";
import type { BlockKind, FileFacts, ImportFact, ExportFact, TagSpan } from "./types.js";
import { sha256 } from "./hash.js";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));
const queriesDir = path.resolve(here, "../queries");

let ready: Promise<void> | null = null;
const languages = new Map<GrammarId, Language>();
const queries = new Map<string, Query>();

const WASM_NAME: Record<GrammarId, string> = {
  typescript: "tree-sitter-typescript.wasm",
  tsx: "tree-sitter-tsx.wasm",
  javascript: "tree-sitter-javascript.wasm",
  python: "tree-sitter-python.wasm",
  go: "tree-sitter-go.wasm",
  rust: "tree-sitter-rust.wasm",
  java: "tree-sitter-java.wasm",
  c: "tree-sitter-c.wasm",
  cpp: "tree-sitter-cpp.wasm",
  c_sharp: "tree-sitter-c_sharp.wasm",
  ruby: "tree-sitter-ruby.wasm",
  php: "tree-sitter-php.wasm",
  kotlin: "tree-sitter-kotlin.wasm",
  swift: "tree-sitter-swift.wasm",
  scala: "tree-sitter-scala.wasm",
  lua: "tree-sitter-lua.wasm",
  bash: "tree-sitter-bash.wasm",
};

function wasmPath(id: GrammarId): string {
  const pkg = path.dirname(require.resolve("tree-sitter-wasms/package.json"));
  const candidates = [
    path.join(pkg, "out", WASM_NAME[id]),
    path.join(pkg, WASM_NAME[id]),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error(`wasm not found for ${id}`);
}

export async function initParser(): Promise<void> {
  if (!ready) {
    ready = (async () => {
      await Parser.init();
    })();
  }
  await ready;
}

async function loadLanguage(id: GrammarId): Promise<Language> {
  const hit = languages.get(id);
  if (hit) return hit;
  await initParser();
  const lang = await Language.load(wasmPath(id));
  languages.set(id, lang);
  return lang;
}

function loadTagsQuery(lang: Language, grammar: GrammarId): Query | null {
  const pack = TAGS_PACK[grammar];
  if (!pack) return null;
  const key = pack;
  const cached = queries.get(key);
  if (cached) return cached;
  const src = fs.readFileSync(path.join(queriesDir, pack), "utf8");
  const q = new Query(lang, src);
  queries.set(key, q);
  return q;
}

function captureKind(cap: string): TagSpan["kind"] {
  const k = cap.replace(/^definition\./, "").replace(/^reference\./, "");
  if (
    k === "function" ||
    k === "method" ||
    k === "class" ||
    k === "type" ||
    k === "enum" ||
    k === "interface" ||
    k === "field" ||
    k === "call" ||
    k === "name"
  ) {
    return k;
  }
  return "function";
}

function extractImportsExports(
  grammar: GrammarId,
  tree: Parser.Tree,
  text: string,
): { imports: ImportFact[]; exports: ExportFact[] } {
  const imports: ImportFact[] = [];
  const exports: ExportFact[] = [];
  const root = tree.rootNode;

  const walk = (node: Parser.SyntaxNode) => {
    if (
      (grammar === "typescript" ||
        grammar === "tsx" ||
        grammar === "javascript") &&
      node.type === "import_statement"
    ) {
      const srcNode = node.childForFieldName("source");
      const source = srcNode
        ? text.slice(srcNode.startIndex + 1, srcNode.endIndex - 1)
        : "";
      const names: string[] = [];
      for (const c of node.descendantsOfType("identifier")) {
        names.push(text.slice(c.startIndex, c.endIndex));
      }
      imports.push({ source, names: [...new Set(names)] });
    }
    if (
      (grammar === "typescript" ||
        grammar === "tsx" ||
        grammar === "javascript") &&
      (node.type === "export_statement" || node.type === "export_clause")
    ) {
      for (const c of node.descendantsOfType("identifier")) {
        exports.push({
          name: text.slice(c.startIndex, c.endIndex),
          kind: node.type,
        });
      }
    }
    if (grammar === "python" && node.type === "import_from_statement") {
      const mod = node.childForFieldName("module_name");
      const source = mod ? text.slice(mod.startIndex, mod.endIndex) : "";
      const names = node
        .descendantsOfType("dotted_name")
        .concat(node.descendantsOfType("identifier"))
        .map((n) => text.slice(n.startIndex, n.endIndex));
      imports.push({ source, names: [...new Set(names)] });
    }
    for (const c of node.namedChildren) walk(c);
  };
  walk(root);
  return { imports, exports };
}

/**
 * Parse one file with tree-sitter + tags.scm baseline.
 * Content-hash is returned for cache keys; caller owns SQLite cache.
 */
export async function parseFileText(
  filePath: string,
  text: string,
): Promise<FileFacts> {
  const content_sha = sha256(text);
  const grammar = grammarForPath(filePath);
  if (!grammar) {
    return {
      path: filePath,
      language: null,
      content_sha,
      definitions: [],
      references: [],
      imports: [],
      exports: [],
      parse_error: "unsupported_language",
    };
  }

  try {
    const lang = await loadLanguage(grammar);
    const parser = new Parser();
    parser.setLanguage(lang);
    const tree = parser.parse(text);
    const q = loadTagsQuery(lang, grammar);
    const definitions: TagSpan[] = [];
    const references: TagSpan[] = [];

    if (q) {
      const matches = q.matches(tree.rootNode);
      for (const m of matches) {
        let name = "";
        let defNode: Parser.SyntaxNode | null = null;
        let role: TagSpan["role"] | null = null;
        let kind: TagSpan["kind"] = "function";
        for (const cap of m.captures) {
          if (cap.name === "name") {
            name = text.slice(cap.node.startIndex, cap.node.endIndex);
          } else if (cap.name.startsWith("definition.")) {
            role = "definition";
            kind = captureKind(cap.name) as BlockKind;
            defNode = cap.node;
          } else if (cap.name.startsWith("reference.")) {
            role = "reference";
            kind = captureKind(cap.name);
            defNode = cap.node;
          }
        }
        if (!role || !defNode || !name) continue;
        const span: TagSpan = {
          kind,
          role,
          name,
          start_line: defNode.startPosition.row + 1,
          end_line: defNode.endPosition.row + 1,
          start_col: defNode.startPosition.column,
          end_col: defNode.endPosition.column,
        };
        if (role === "definition") definitions.push(span);
        else references.push(span);
      }
    }

    const { imports, exports } = extractImportsExports(grammar, tree, text);
    parser.delete();
    return {
      path: filePath,
      language: grammar,
      content_sha,
      definitions,
      references,
      imports,
      exports,
    };
  } catch (err) {
    return {
      path: filePath,
      language: grammar,
      content_sha,
      definitions: [],
      references: [],
      imports: [],
      exports: [],
      parse_error: err instanceof Error ? err.message : String(err),
    };
  }
}

/** Parallel parse of many files (Promise pool). */
export async function parseFilesParallel(
  files: Array<{ path: string; text: string }>,
  concurrency = 8,
): Promise<FileFacts[]> {
  await initParser();
  const out: FileFacts[] = new Array(files.length);
  let i = 0;
  async function worker() {
    while (i < files.length) {
      const idx = i++;
      const f = files[idx]!;
      out[idx] = await parseFileText(f.path, f.text);
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(concurrency, files.length) }, () => worker()),
  );
  return out;
}
