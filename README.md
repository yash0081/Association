# Associations (rewrite)

Git-based, on-demand project indexing. A **project** is a git repository.

## Part 1 — pin + diff

Pin a baseline (feature branch-off / empty tree / HEAD), snapshot into private staging, then `git diff`.

## Part 2 — blocks (narrow slice)

**Not** the full Graphify product. We use:

- `web-tree-sitter` + `tree-sitter-wasms` grammars
- GitHub-style **`tags.scm`** queries for defs/refs enclosure
- A **thin** same-file → imports → name resolver (known / unknown / ambiguous)
- SQLite content-hash parse cache, symbol table, reverse index, 1° undiffed context

## Install

```bash
npm install
```

## CLI

```bash
npm run assoc -- projects add .
npm run assoc -- start <projectId>
npm run assoc -- diff <projectId>
npm run assoc -- analyze <projectId>
npm run assoc -- analyze <projectId> --full-index
npm run assoc -- blocks <projectId>
```

Data: `~/Library/Application Support/Associations/`

Old monorepo remains on branch `master` for reference.
