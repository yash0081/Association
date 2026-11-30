"""Parse manifests and config files (docs/spec_indexing.md, "Parse manifests and config files").

Each result is a file path or ``module:function``, resolved to a block:

  package.json      main, module, exports (any depth), bin, scripts (command split, file args taken)
  pyproject.toml    [project.scripts], [project.gui-scripts], [tool.poetry.scripts]   ("pkg.mod:func")
  Cargo.toml        [[bin]] (+ the implicit src/main.rs)
  *.go / *.rs       ``package main`` + ``func main()`` / ``fn main()``      (no grammar in the slice: found by regex)
  Dockerfile        CMD / ENTRYPOINT, exec form and shell form, continuation lines
  Procfile          ``name: command``
  .github/workflows/*.y(a)ml   ``run:`` lines (single line and ``|`` / ``>`` block scalars; no YAML library: hand-parsed)

Resolution. A file path becomes the file-level block ``<file>::`` (a script's whole body is what runs). ``module:attr``
becomes the block named ``attr`` in that module, or the module's file-level block when ``attr`` is not a block
(``app.main:app`` - a variable). Paths are tried relative to the manifest's directory, then to the repo root (a Dockerfile
WORKDIR is tried too), ``dist/ build/ lib/ out/`` -> ``src/`` and ``.js`` -> ``.ts`` are swapped (the index skips build
output), and as a last resort a path that is the unique suffix of one indexed file wins. Targets that resolve to nothing
are kept in ``Manifests.unresolved`` (never dropped silently). Go and Rust mains are not indexed: their block id is
``<file>::main`` and ``indexed`` is False.

Command parsing. Split on ``&& || ; |``, shlex, skip env assignments and ``cd/echo/...`` segments (wrappers like ``npx``/``sudo``/``tsx`` simply are not
files); a token
with a code extension (.py .js .mjs .cjs .ts .tsx .jsx .sh) is a file, ``python -m mod`` is a module, ``mod:attr`` (uvicorn,
gunicorn) is a module + function; ``npm run x`` is not followed.

Repo type (library | application | unknown), per manifest root:
  package.json  application if ``private`` or it depends on a framework/server (next, react-scripts, express ...) ... and has no
                ``main/module/exports``; library when it publishes (not private) and has main/module/exports/types.
  pyproject     library unless it depends on a server framework (fastapi flask django uvicorn gunicorn ...) or a Dockerfile /
                Procfile sits beside it.
  Cargo.toml    library if ``[lib]`` or src/lib.rs, application if a bin target.
"""
from __future__ import annotations

import json
import posixpath
import re
import shlex
import tomllib
from dataclasses import asdict, dataclass, field

from symbols.resolve import SKIP_DIRS, ModuleResolver
from symbols.table import SymbolIndex

CODE_EXTS = (".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".sh")
_RUNNERS = {"npm", "pnpm", "yarn", "bun"}
_BUILD_DIRS = ("dist", "build", "lib", "out")
_SERVER_PY = re.compile(r"^(fastapi|flask|django|uvicorn|gunicorn|starlette|aiohttp|sanic|tornado|celery|streamlit)\b", re.I)
_APP_JS = {"next", "react-scripts", "express", "fastify", "koa", "@nestjs/core", "nuxt", "vite", "electron", "@remix-run/node",
           "@sveltejs/kit", "astro", "hono"}
_MOD_ATTR = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")


@dataclass(frozen=True)
class ManifestTarget:
    block_id: str
    file: str
    source: str            # "package.json:bin", "pyproject:project.scripts", "Dockerfile:CMD", "ci:.github/workflows/x.yml" ...
    manifest: str          # path of the manifest the target came from
    kind: str              # kind hint: process_entry | cli | public_api
    line: int              # line in the manifest
    text: str              # the manifest text that named it
    indexed: bool = True


@dataclass(frozen=True)
class Unresolved:
    manifest: str
    source: str
    text: str
    line: int


@dataclass(frozen=True)
class RepoType:
    root: str              # directory of the manifest ("" = repo root)
    kind: str              # library | application | unknown
    manifest: str
    evidence: str


@dataclass
class Manifests:
    targets: list[ManifestTarget] = field(default_factory=list)
    repo_types: dict[str, RepoType] = field(default_factory=dict)
    unresolved: list[Unresolved] = field(default_factory=list)
    entry_files: dict[str, list[str]] = field(default_factory=dict)      # package root -> main/module/exports files

    def type_of(self, file: str) -> RepoType | None:
        """The repo type of the nearest manifest root above `file`."""
        d = posixpath.dirname(file)
        while True:
            if d in self.repo_types:
                return self.repo_types[d]
            if d == "":
                return None
            d = posixpath.dirname(d)


# ---- command parsing ------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CmdRef:
    kind: str              # file | module | modattr
    value: str


def refs_from_tokens(tokens: list[str]) -> list[CmdRef]:
    out: list[CmdRef] = []
    toks = list(tokens)
    while toks and re.match(r"^[A-Za-z_]\w*=", toks[0]):
        toks.pop(0)
    if not toks or toks[0] in ("cd", "echo", "export", "set", "test", "[", "mkdir", "cp", "mv", "rm"):
        return out
    if toks[0] in _RUNNERS:
        return out
    if toks[0] in ("sh", "bash") and len(toks) >= 3 and toks[1] == "-c":
        return refs_from_command(toks[2])
    prev = ""
    for i, t in enumerate(toks):
        if t in ("-m",) and i + 1 < len(toks) and re.match(r"^[A-Za-z_][\w.]*$", toks[i + 1]):
            out.append(CmdRef("module", toks[i + 1]))
        elif t.startswith("-") or "://" in t or re.match(r"^[A-Za-z_]\w*=", t):
            pass
        elif _MOD_ATTR.match(t) and i > 0 and prev != "-m":
            out.append(CmdRef("modattr", t))
        elif t.endswith(CODE_EXTS) and not t.startswith("$"):
            out.append(CmdRef("file", t[2:] if t.startswith("./") else t))
        prev = t
    return out


def refs_from_command(cmd: str) -> list[CmdRef]:
    out: list[CmdRef] = []
    for part in re.split(r"&&|\|\||;|\|", cmd):
        part = part.strip()
        if not part:
            continue
        try:
            toks = shlex.split(part)
        except ValueError:
            toks = part.split()
        out += refs_from_tokens(toks)
    return out


# ---- the collector --------------------------------------------------------------------------------------------
def _line_of(text: str, needle: str, start: int = 1) -> int:
    for i, ln in enumerate(text.splitlines(), 1):
        if i >= start and needle in ln:
            return i
    return 1


class _Collector:
    def __init__(self, index: SymbolIndex):
        self.index = index
        self.snap = index.snapshot
        self.resolver = ModuleResolver(self.snap)
        self.res = Manifests()
        self.paths = [p for p in sorted(self.snap.paths) if not any(s in p.split("/") for s in SKIP_DIRS)]

    # -- resolution
    def text(self, path: str) -> str:
        return (self.snap.read(path) or b"").decode("utf8", "replace")

    def file_block(self, file: str) -> str | None:
        rec = self.index.records.get(file)
        if rec is None:
            return None
        hit = next((b["id"] for b in rec.blocks if b["kind"] == "file"), None)
        return hit or f"{file}::"

    def find_file(self, rel: str, bases: list[str]) -> str | None:
        rel = rel[2:] if rel.startswith("./") else rel
        for base in bases:
            p = posixpath.normpath(posixpath.join(base, rel))
            if p.startswith(".."):
                continue
            parts = p.split("/")
            cands = [p] + ["/".join(parts[:i] + ["src"] + parts[i + 1:]) for i, s in enumerate(parts[:-1]) if s in _BUILD_DIRS]
            for c in cands:
                hit = self.resolver._js_file(c) if not c.endswith(".py") else (c if c in self.resolver.files else None)
                if hit and hit in self.index.records:
                    return hit
        suffix = [f for f in self.index.records if f == rel or f.endswith("/" + rel)]
        if len(suffix) == 1:
            return suffix[0]
        if not suffix and not rel.endswith(".py"):                       # `cli.js` built from src/cli.ts
            stem = posixpath.splitext(rel)[0]
            hits = [f for f in self.index.records if posixpath.splitext(f)[0] == stem or posixpath.splitext(f)[0].endswith("/" + stem)]
            if len(hits) == 1:
                return hits[0]
        return None

    def add_file(self, manifest, source, kind, rel, bases, text, line) -> bool:
        f = self.find_file(rel, bases)
        blk = f and self.file_block(f)
        if not blk:
            self.res.unresolved.append(Unresolved(manifest, source, text, line))
            return False
        self.res.targets.append(ManifestTarget(blk, f, source, manifest, kind, line, text))
        return True

    def add_module(self, manifest, source, kind, spec, base, text, line, *, attr_required=False) -> bool:
        module, _, attr = spec.partition(":")
        fake = posixpath.join(base, "x.py") if base else "x.py"
        res = self.resolver.resolve_python(module, fake)
        path = res.path if res.tag == "internal" else None
        if path is not None and path not in self.index.records:
            for c in (posixpath.join(path, "__main__.py"), posixpath.join(path, "__init__.py")):
                if c in self.index.records:
                    path = c
                    break
        if path is None or path not in self.index.records:
            self.res.unresolved.append(Unresolved(manifest, source, text, line))
            return False
        blk = next((b["id"] for b in self.index.records[path].blocks if attr and b["name_path"] == attr and b["kind"] != "file"), None)
        blk = blk or self.file_block(path)
        self.res.targets.append(ManifestTarget(blk, path, source, manifest, kind, line, text))
        return True

    def add_refs(self, manifest, source, kind, refs, bases, text, line):
        for r in refs:
            if r.kind == "file":
                self.add_file(manifest, source, kind, r.value, bases, text, line)
            else:
                base = bases[0]
                self.add_module(manifest, source, kind, r.value, base, text, line)

    # -- manifests
    def package_json(self, path: str):
        raw = self.text(path)
        try:
            pj = json.loads(raw)
        except ValueError:
            return
        if not isinstance(pj, dict):
            return
        d = posixpath.dirname(path)
        bases = [d, ""] if d else [""]
        has_entry = any(pj.get(k) for k in ("main", "module", "exports", "types"))
        deps = {**(pj.get("dependencies") or {}), **(pj.get("devDependencies") or {}), **(pj.get("peerDependencies") or {})}
        app_dep = sorted(_APP_JS & set(deps))
        if pj.get("private") or (app_dep and not has_entry):
            kind = "application"
            why = "private" if pj.get("private") else f"depends on {app_dep[0]}"
        elif has_entry:
            kind, why = "library", "publishes main/module/exports"
        else:
            kind, why = "unknown", "no main/module/exports"
        self.res.repo_types[d] = RepoType(d, kind, path, why)
        hint = "public_api" if kind == "library" else "process_entry"
        files: list[str] = []

        def entry(src: str, rel: str):
            if not rel.startswith(".") and not rel.startswith("/") and "/" not in rel and not rel.endswith(CODE_EXTS):
                return
            if self.add_file(path, src, hint, rel, bases, rel, _line_of(raw, rel)):
                files.append(self.res.targets[-1].file)

        for key in ("main", "module"):
            if isinstance(pj.get(key), str):
                entry(f"package.json:{key}", pj[key])

        def walk(x):
            if isinstance(x, str):
                if x.startswith("./") and not x.endswith(".d.ts") and not x.endswith(".json"):
                    entry("package.json:exports", x)
            elif isinstance(x, dict):
                for k, v in x.items():
                    if k != "types":
                        walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(pj.get("exports"))
        bins = pj.get("bin")
        for name, rel in ({pj.get("name", ""): bins} if isinstance(bins, str) else (bins or {})).items():
            if isinstance(rel, str):
                self.add_file(path, "package.json:bin", "cli", rel, bases, f"{name}: {rel}", _line_of(raw, rel))
        for name, cmd in (pj.get("scripts") or {}).items():
            if isinstance(cmd, str):
                self.add_refs(path, "package.json:scripts", "process_entry", refs_from_command(cmd), bases,
                              f"{name}: {cmd}", _line_of(raw, cmd[:30]))
        self.res.entry_files[d] = files

    def pyproject(self, path: str):
        raw = self.text(path)
        try:
            t = tomllib.loads(raw)
        except tomllib.TOMLDecodeError:
            return
        d = posixpath.dirname(path)
        deps = list((t.get("project") or {}).get("dependencies") or [])
        deps += list(((t.get("tool") or {}).get("poetry") or {}).get("dependencies") or {})
        server = next((x for x in deps if _SERVER_PY.match(x.strip())), None)
        sibling = next((n for n in ("Dockerfile", "Procfile") if posixpath.join(d, n) in self.paths), None)
        if server or sibling:
            self.res.repo_types[d] = RepoType(d, "application", path, f"depends on {server}" if server else f"{sibling} beside it")
        else:
            self.res.repo_types[d] = RepoType(d, "library", path, "pyproject without server framework / Dockerfile")
        tables = [("project.scripts", (t.get("project") or {}).get("scripts")),
                  ("project.gui-scripts", (t.get("project") or {}).get("gui-scripts")),
                  ("tool.poetry.scripts", ((t.get("tool") or {}).get("poetry") or {}).get("scripts"))]
        for name, tbl in tables:
            for script, spec in (tbl or {}).items():
                if isinstance(spec, str) and ":" in spec:
                    self.add_module(path, f"pyproject:{name}", "cli", spec.strip(), d, f"{script} = {spec}", _line_of(raw, spec))

    def cargo(self, path: str):
        raw = self.text(path)
        try:
            t = tomllib.loads(raw)
        except tomllib.TOMLDecodeError:
            return
        d = posixpath.dirname(path)
        j = lambda p: posixpath.join(d, p) if d else p
        bins = list(t.get("bin") or [])
        name = (t.get("package") or {}).get("name")
        has_lib = "lib" in t or j("src/lib.rs") in self.paths
        paths = [(b.get("path") or (f"src/bin/{b['name']}.rs" if b.get("name") != name else "src/main.rs"), b.get("name")) for b in bins]
        if j("src/main.rs") in self.paths and "src/main.rs" not in [p for p, _ in paths]:
            paths.append(("src/main.rs", name))
        self.res.repo_types[d] = RepoType(d, "library" if has_lib and not paths else "application" if paths else "unknown", path,
                                          "[lib] / src/lib.rs" if has_lib and not paths else "bin target" if paths else "no targets")
        for rel, bname in paths:
            f = j(rel)
            if f in self.paths:
                self.res.targets.append(ManifestTarget(f"{f}::main", f, "Cargo.toml:bin", path, "process_entry",
                                                       _line_of(raw, rel if rel != "src/main.rs" else "[[bin]]"), f"{bname}: {rel}",
                                                       indexed=f in self.index.records))
            else:
                self.res.unresolved.append(Unresolved(path, "Cargo.toml:bin", f"{bname}: {rel}", 1))

    def native_mains(self):
        for p in self.paths:
            if p.endswith(".go") and not p.endswith("_test.go"):
                src = self.text(p)
                if re.search(r"^package\s+main\b", src, re.M) and (m := re.search(r"^func\s+main\s*\(\s*\)", src, re.M)):
                    self.res.targets.append(ManifestTarget(f"{p}::main", p, "go:main", p, "process_entry",
                                                           src[:m.start()].count("\n") + 1, "func main()", p in self.index.records))
            elif p.endswith(".rs") and p not in {t.file for t in self.res.targets}:
                src = self.text(p)
                if (m := re.search(r"^(pub\s+)?(async\s+)?fn\s+main\s*\(\s*\)", src, re.M)) and posixpath.basename(p) == "main.rs":
                    self.res.targets.append(ManifestTarget(f"{p}::main", p, "rust:main", p, "process_entry",
                                                           src[:m.start()].count("\n") + 1, "fn main()", p in self.index.records))

    def dockerfile(self, path: str):
        d = posixpath.dirname(path)
        workdir = ""
        raw = self.text(path)
        lines = raw.splitlines()
        i = 0
        while i < len(lines):
            start, ln = i + 1, lines[i].strip()
            while ln.endswith("\\") and i + 1 < len(lines):
                i += 1
                ln = ln[:-1].rstrip() + " " + lines[i].strip()
            i += 1
            if not ln or ln.startswith("#"):
                continue
            ins, _, rest = ln.partition(" ")
            ins, rest = ins.upper(), rest.strip()
            if ins == "WORKDIR":
                workdir = rest.lstrip("/")
            elif ins in ("CMD", "ENTRYPOINT"):
                bases = [x for x in (posixpath.join(d, workdir) if workdir else None, d, "") if x is not None]
                if rest.startswith("["):
                    try:
                        refs = refs_from_tokens([str(x) for x in json.loads(rest)])
                    except ValueError:
                        refs = refs_from_command(rest)
                else:
                    refs = refs_from_command(rest)
                self.add_refs(path, f"Dockerfile:{ins}", "process_entry", refs, bases, ln, start)

    def procfile(self, path: str):
        d = posixpath.dirname(path)
        for n, ln in enumerate(self.text(path).splitlines(), 1):
            m = re.match(r"^\s*([\w.-]+)\s*:\s*(.+)$", ln)
            if m and not ln.lstrip().startswith("#"):
                self.add_refs(path, "Procfile", "process_entry", refs_from_command(m.group(2)), [d, ""], ln.strip(), n)

    def workflow(self, path: str):
        lines = self.text(path).splitlines()
        i = 0
        while i < len(lines):
            m = re.match(r"^(\s*)(?:-\s+)?run:\s*(.*)$", lines[i])
            if not m:
                i += 1
                continue
            indent, val, start = len(m.group(1)), m.group(2).strip(), i + 1
            cmds: list[tuple[int, str]] = []
            if re.match(r"^[|>][+-]?\d*$", val):
                i += 1
                while i < len(lines) and (not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > indent):
                    if lines[i].strip():
                        cmds.append((i + 1, lines[i].strip()))
                    i += 1
            else:
                cmds.append((start, val.strip("'\"")))
                i += 1
            joined: list[tuple[int, str]] = []
            for ln, c in cmds:                                               # `\` continuation
                if joined and joined[-1][1].endswith("\\"):
                    joined[-1] = (joined[-1][0], joined[-1][1][:-1].rstrip() + " " + c)
                else:
                    joined.append((ln, c))
            for ln, c in joined:
                self.add_refs(path, f"ci:{path}", "process_entry", refs_from_command(c), [""], c, ln)

    def run(self) -> Manifests:
        for p in self.paths:
            base = posixpath.basename(p)
            if base == "package.json":
                self.package_json(p)
            elif base == "pyproject.toml":
                self.pyproject(p)
            elif base == "Cargo.toml":
                self.cargo(p)
            elif base == "Dockerfile" or base.startswith("Dockerfile.") or base.endswith(".Dockerfile"):
                self.dockerfile(p)
            elif base == "Procfile":
                self.procfile(p)
            elif p.startswith(".github/workflows/") and p.endswith((".yml", ".yaml")):
                self.workflow(p)
        self.native_mains()
        seen: set[tuple] = set()
        uniq = []
        for t in self.res.targets:
            key = (t.block_id, t.source, t.manifest, t.line)
            if key not in seen:
                seen.add(key)
                uniq.append(t)
        self.res.targets = uniq
        return self.res


def parse_manifests(index: SymbolIndex) -> Manifests:
    return _Collector(index).run()


def is_manifest_input(path: str) -> bool:
    """A file the manifest step reads: manifests, Dockerfiles, Procfiles, CI workflows, and Go/Rust sources (their mains)."""
    if any(s in path.split("/") for s in SKIP_DIRS):
        return False
    base = posixpath.basename(path)
    return (base in ("package.json", "pyproject.toml", "Cargo.toml", "Procfile") or base == "Dockerfile"
            or base.startswith("Dockerfile.") or base.endswith(".Dockerfile") or base.endswith((".go", ".rs"))
            or (path.startswith(".github/workflows/") and base.endswith((".yml", ".yaml"))))


def manifests_to_json(m: Manifests) -> dict:
    return {"targets": [asdict(t) for t in m.targets], "unresolved": [asdict(u) for u in m.unresolved],
            "repo_types": {k: asdict(v) for k, v in m.repo_types.items()}, "entry_files": m.entry_files}


def manifests_from_json(d: dict) -> Manifests:
    return Manifests(targets=[ManifestTarget(**t) for t in d["targets"]], unresolved=[Unresolved(**u) for u in d["unresolved"]],
                     repo_types={k: RepoType(**v) for k, v in d["repo_types"].items()}, entry_files=d["entry_files"])
