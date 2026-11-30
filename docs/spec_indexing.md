Getting diffed code and undiffed code blocks (as well as general indexing):

* Graphify tree sitter (Graphify \= the open-source project; we reuse its parsers/extractors/resolvers)  
* Parse tree sitters with the 7 custom parsers (find files, extract declarations, per language resolvers for edges) and 33 tree sitter grammars, cache file's content hash (skip reparsing if hash unchanged). Per language extractors, resolvers, use tags.scm as a baseline (tags.scm gives definitions/references only; resolution is done by the resolvers) (before edge creation we can do parallel file parsing; edge resolution runs after all files are parsed)  
* Previous points was parsing setup  
* Parse old and new version of changed file (old \= file at base commit, i.e. branch-off point/merge-base; new \= file at HEAD; read via git)  
  * Map each changed line range to the innermost function, method, class, type, enum, interface that contains it (deleted lines → old tree, added lines → new tree, modified → both)  
    * innermost **named** declaration; anonymous functions/lambdas/closures belong to their enclosing named block  
    * changes outside any declaration (module-level code, top-level statements, comments between declarations) → one file-level block per file  
  * If changed range covers several declarations, get one block per declaration, not a giant file sized block  
  * Imports, exports, etc are attached as file metadata  
* Block status: modified, added, deleted, moved/rename (look at old, new filepaths; file renames via git rename detection; block moved/renamed \= identity key is new but content hash matches or nearly matches a deleted block)  
* Hash blocks: two hashes per block  
  * identity key: filepath \+ name path, add parameter-signature digest for overloads with same name (not a counter, counters shift when overloads are inserted)  
  * content hash: normalized block body (used for move/rename detection and caching)  
* What tree sitter can't parse: language with new grammar → block is changed line \+ 3 surrounding lines each side, config and docs and generated files → one block/file, docs are only important one out of these for now (docs \= markdown; split into one block per heading section)  
  * generated files detected via .gitattributes linguist-generated, "DO NOT EDIT"/"generated" headers, and path patterns (dist/, build/, \*\_pb2.py, *.gen.*)  
* Symbol table:  
  * List of where each name is defined in a repo (whole repo at base commit, with PR changes overlaid; for this case scoped to the PR's repo) (initial run is time intensive but then we cache and only update for changed files/blocks)  
    * When parsing files also record where each name (caller) is mentioned, and reverse index (what calls an identifier for block); each mention stores (enclosing block id, line number)  
* Use graphify resolver for edges (dependencies, block connections): look at what tree says, check same file, follow imports, then use receivers type for obj.method(), mark as known, unknown, ambiguous, or external (resolves to a library outside the repo)  
  * every edge stores: source block, target (block id or external name), kind, resolution status, source line number (needed later for slicing)  
* Dependency extraction  
  * Containment, import, call, type reference, inheritance, implements  
  * Shared state (data flow between blocks): Tree (find self.x=global assignments, and reads of the same name)  
    * key instance attributes as class \+ attribute, globals as module \+ name  
    * record writes and reads separately; add edge writer → reader  
* Finding one degree context blocks (undiffed related blocks, one hop from changed blocks only):  
  * Outgoing (cheap, just see calls) or incoming (reverse index; ripgrep only as fallback for names missing from the index, parse matched files as long as there aren't too many matched files (max 50), rank context blocks based on dependency edge strength, only use resolved edges, keep top 10 per changed block)  
  * edge strength \= kind weight (call \> type ref/inheritance \> shared state \> import) × resolution (known only)  
* Indexing (Finding triggers \= entry points into the code; product flows/traces are built from triggers later, not in this stage):  
  * Read file imports and tag names as internal or external (module inside repo is internal, otherwise its external) → must run **before** edge resolution since the resolver uses it  
    * deterministic first: module path exists in repo, monorepo workspace packages, path aliases (tsconfig paths etc.), src layouts  
    * have agents check cheaply in bulk (parallelized batched calls) only for imports code couldn't resolve  
    * also: a variable created from an external name (router \= APIRouter()) is external  
  * Per block facts:  
    * During tree sitter phase:  
      * Decorators (text \+ whether the decorator's root name is external)  
      * Exported (python: top-level, no leading \_, in **all** if present; JS/TS: inside export statement)  
      * Signature (declaration signature \= declaration text from start up to where the body begins, e.g. def f(a: A) \-\> B)  
      * Filepath (+ flag if under test/ or generated paths)  
    * After edge resolution:  
      * Passed into (block is referenced, not called, as an argument to another call; record callee, argument position, whether callee is external)  
      * Known callers (count of known incoming call edges)  
  * Parse manifests and config files (load JSON/TOML/YAML, read fields; each result is a file path or module:function → resolve to block via symbol table):  
    * package.json: main, bin, exports, scripts (split command, take file argument)  
    * pyproject: \[project.scripts\]; Cargo.toml: \[\[bin\]\]; Go: package main \+ func main  
    * Dockerfile CMD/ENTRYPOINT, Procfile, CI run: lines (handle like scripts)  
  * Detect hubs (blocks with a bunch of ingoing connections: top \~1% by known incoming edges or \>20, AND callers spread across many directories/modules); hubs stay in graph but traversal doesn't pass through them  
  * Mark triggers based on criteria:  
    * certain: language mains, manifest/config targets, test functions (separate class), exports of library repos  
    * likely: 0 known callers \+ external decorator; 0 known callers \+ passed into external call; file-based route conventions (app/**/page.tsx, pages/**)  
    * root candidates: 0 known callers and none of the above  
  * Give agents cards and triggers in parallelized batches and see if they match (i.e. confirm/label them). Same agentic protocol where we have compressed summary and we check whether we need to investigate or not the compressed item  
    * input: only likely triggers \+ root candidates, scoped to PR (walk backward from changed blocks over known non-hub edges to roots), grouped by pattern key (same decorator/passed-into callee/path pattern) so one label covers a group  
    * card \= per block facts \+ short repo header (deps, manifest lines)  
    * agent may request full block code only if card is unclear (small budget)  
    * output: trigger yes/no/unsure, kind (fixed list: process entry, cli, http route, event/message, scheduled, ui entry, serverless, lifecycle/plugin, public api, test), label (e.g. POST /orders), cited evidence (line)  
    * code checks cited evidence exists at that line; cache labels by content hash \+ pattern key  
  * Compute trigger distance via bfs (forward from each trigger, known edges only, not through hubs; per block record which triggers reach it, min distance, reach count per trigger kind, tests counted separately)  
* Stage order (each depends on previous): parse → imports internal/external → symbol table \+ reverse index → edge resolution → per block facts → manifests \+ hubs → mark triggers → agent cards → bfs  
* Incremental updates: changed file → reparse it, update its symbols/edges/facts; manifest changed → rerun manifest step; dependencies changed → rerun internal/external tagging; rerun agent cards only for new/changed roots  
  - 