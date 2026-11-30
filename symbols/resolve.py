"""Deterministic module resolution: does an import specifier point at a path inside the repo?

Rules (first match wins), per language
  python   relative (leading dots)  -> resolved against the importing file's package; missing -> unknown
           absolute                 -> tried under, in order: for each directory from the importing file up to the
                                       repo root: `<dir>/src` and `<dir>` itself (when it is not a package, i.e. has no
                                       __init__.py - a package dir is not a sys.path root; the repo root always is),
                                       then the source roots of workspace members (pyproject [tool.uv.workspace]).
                                       found -> internal; the first segment exists in a root but the full path does not
                                       -> unknown; first segment nowhere in the repo -> external (stdlib/third-party)
           dynamic (non-literal)    -> unknown
  js/ts    relative                 -> file/dir resolution (extensions, index.*, ts<->js swap); missing -> unknown
           tsconfig/jsconfig paths  -> nearest config (+`extends`): longest matching pattern; matched but no target in
                                       the repo -> unknown
           baseUrl                  -> bare specifier looked up under baseUrl
           workspace package        -> package.json `workspaces` / pnpm-workspace.yaml members, by package name
                                       (and `name/sub/path`); package matched but subpath missing -> unknown
           otherwise                -> external (bare package, node: builtin, URL)
  go       module path prefix of a go.mod found in the repo (go.work `use` dirs flagged as workspace)
           -> internal (dir must exist, else unknown); otherwise external
A path that cannot be decided (broken relative import, alias/package that should be internal but isn't there,
dynamic import) is "unknown": it goes to `classify_unresolved_imports` (symbols/tags.py).
"""
from __future__ import annotations

import json
import posixpath
import re
import tomllib
from dataclasses import dataclass, field

from .snapshot import RepoSnapshot

JS_EXTS = (".ts", ".tsx", ".d.ts", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".json")
_SWAP = {".js": (".ts", ".tsx", ".d.ts"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}
INDEX_NAMES = tuple("index" + e for e in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".cts", ".json"))
SKIP_DIRS = ("node_modules", ".git", ".venv", "venv", "site-packages", "__pycache__")


@dataclass(frozen=True)
class Resolution:
    tag: str                 # internal | external | unknown
    path: str | None         # repo path (file, or directory for packages) when internal
    how: str
    reason: str = ""


def _norm(p: str) -> str | None:
    n = posixpath.normpath(p)
    if n == ".":
        return ""
    return None if n.startswith("..") or n.startswith("/") else n


def _join(*parts: str) -> str | None:
    return _norm(posixpath.join(*[p for p in parts if p != ""] or [""]))


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments (outside strings) and trailing commas."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        else:
            out.append(c)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def _glob_re(pattern: str) -> re.Pattern:
    pattern = pattern.strip().lstrip("./").rstrip("/")
    segs = pattern.split("/")
    parts = []
    for s in segs:
        if s == "**":
            parts.append("(?:[^/]+/)*[^/]*")
        else:
            parts.append(re.escape(s).replace(r"\*", "[^/]*").replace(r"\?", "[^/]"))
    return re.compile("^" + "/".join(parts) + "$")


@dataclass
class TsConfig:
    dir: str
    base_url: str | None = None                                     # repo path
    paths: list[tuple[str, list[str], str]] = field(default_factory=list)   # (pattern, targets, base dir)


class ModuleResolver:
    def __init__(self, snap: RepoSnapshot):
        self.snap = snap
        self.files = {p for p in snap.paths if not any(s in p.split("/") for s in SKIP_DIRS)}
        self.dirs: set[str] = {""}
        self.py_dirs: set[str] = set()
        for p in self.files:
            parts = p.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                d = "/".join(parts[:i])
                self.dirs.add(d)
                if p.endswith(".py"):
                    self.py_dirs.add(d)
        self.diagnostics: list[str] = []
        self._ts: dict[str, TsConfig | None] = {}
        self.js_workspaces: dict[str, str] = self._js_workspaces()
        self.py_roots: list[str] = self._py_workspace_roots()
        self.go_modules: list[tuple[str, str, bool]] = self._go_modules()

    # ---- file helpers ------------------------------------------------------------------------------------
    def _json(self, path: str, jsonc: bool = False):
        data = self.snap.read(path)
        if data is None:
            return None
        try:
            text = data.decode("utf8", "replace")
            return json.loads(strip_jsonc(text) if jsonc else text)
        except ValueError as e:
            self.diagnostics.append(f"{path}: unparseable JSON ({e})")
            return None

    def _match_dirs(self, base: str, patterns: list[str], candidates: set[str]) -> list[str]:
        inc = [p for p in patterns if not p.startswith("!")]
        exc = [p[1:] for p in patterns if p.startswith("!")]

        def rel(pat):
            return _glob_re(pat) if base == "" else _glob_re(posixpath.join(base, pat.strip().lstrip("./")))
        inc_re, exc_re = [rel(p) for p in inc], [rel(p) for p in exc]
        return sorted(d for d in candidates
                      if any(r.match(d) for r in inc_re) and not any(r.match(d) for r in exc_re))

    # ---- workspaces ----------------------------------------------------------------------------------------
    def _js_workspaces(self) -> dict[str, str]:
        pkg_dirs = {posixpath.dirname(p) for p in self.files if posixpath.basename(p) == "package.json"}
        result: dict[str, str] = {}
        for p in sorted(self.files):
            base = posixpath.dirname(p)
            patterns: list[str] = []
            if posixpath.basename(p) == "package.json":
                pj = self._json(p)
                ws = pj.get("workspaces") if isinstance(pj, dict) else None
                if isinstance(ws, dict):
                    ws = ws.get("packages")
                if isinstance(ws, list):
                    patterns = [w for w in ws if isinstance(w, str)]
            elif posixpath.basename(p) == "pnpm-workspace.yaml":
                data = self.snap.read(p) or b""
                in_pk = False
                for line in data.decode("utf8", "replace").splitlines():
                    if re.match(r"^packages\s*:", line):
                        in_pk = True
                    elif in_pk and re.match(r"^\s*-\s*", line):
                        patterns.append(re.sub(r"^\s*-\s*", "", line).split("#")[0].strip().strip("'\""))
                    elif in_pk and line.strip() and not line.startswith((" ", "\t", "-")):
                        in_pk = False
            for d in self._match_dirs(base, patterns, pkg_dirs):
                pj = self._json(posixpath.join(d, "package.json") if d else "package.json")
                if isinstance(pj, dict) and isinstance(pj.get("name"), str):
                    result[pj["name"]] = d
        return result

    def _py_workspace_roots(self) -> list[str]:
        proj_dirs = {posixpath.dirname(p) for p in self.files if posixpath.basename(p) == "pyproject.toml"}
        roots: list[str] = []
        for p in sorted(self.files):
            if posixpath.basename(p) != "pyproject.toml":
                continue
            try:
                data = tomllib.loads((self.snap.read(p) or b"").decode("utf8", "replace"))
            except tomllib.TOMLDecodeError as e:
                self.diagnostics.append(f"{p}: unparseable TOML ({e})")
                continue
            ws = data.get("tool", {}).get("uv", {}).get("workspace", {})
            members = [m for m in ws.get("members", []) if isinstance(m, str)]
            members += ["!" + m for m in ws.get("exclude", []) if isinstance(m, str)]
            for d in self._match_dirs(posixpath.dirname(p), members, proj_dirs):
                src = posixpath.join(d, "src") if d else "src"
                roots.append(src if src in self.dirs else d)
        return roots

    def _go_modules(self) -> list[tuple[str, str, bool]]:
        use_dirs: set[str] = set()
        for p in self.files:
            if posixpath.basename(p) == "go.work":
                text = (self.snap.read(p) or b"").decode("utf8", "replace")
                text = re.sub(r"//[^\n]*", "", text)
                found = re.findall(r"^\s*use\s+(\S+)\s*$", text, re.M)
                for block in re.findall(r"use\s*\(([^)]*)\)", text):
                    found += block.split()
                for d in found:
                    nd = _join(posixpath.dirname(p), d.strip('"'))
                    if nd is not None:
                        use_dirs.add(nd)
        mods = []
        for p in sorted(self.files):
            if posixpath.basename(p) == "go.mod" and "vendor" not in p.split("/"):
                m = re.search(r"^\s*module\s+(\S+)", (self.snap.read(p) or b"").decode("utf8", "replace"), re.M)
                if m:
                    d = posixpath.dirname(p)
                    mods.append((m.group(1).strip('"'), d, d in use_dirs))
        return sorted(mods, key=lambda t: -len(t[0]))

    # ---- tsconfig ------------------------------------------------------------------------------------------
    def _load_tsconfig(self, path: str, depth: int = 0) -> TsConfig | None:
        data = self._json(path, jsonc=True)
        if not isinstance(data, dict) or depth > 5:
            return None
        d = posixpath.dirname(path)
        cfg = TsConfig(dir=d)
        ext = data.get("extends")
        for e in ([ext] if isinstance(ext, str) else ext if isinstance(ext, list) else []):
            if isinstance(e, str) and e.startswith("."):
                ep = _join(d, e if e.endswith(".json") else e + ".json")
                if ep and ep in self.files:
                    parent = self._load_tsconfig(ep, depth + 1)
                    if parent:
                        cfg.base_url, cfg.paths = parent.base_url, list(parent.paths)
        co = data.get("compilerOptions") or {}
        if isinstance(co.get("baseUrl"), str):
            cfg.base_url = _join(d, co["baseUrl"])
        if isinstance(co.get("paths"), dict):
            base = cfg.base_url if (isinstance(co.get("baseUrl"), str) or cfg.base_url is not None) else d
            cfg.paths = [(k, [t for t in v if isinstance(t, str)], base if base is not None else d)
                         for k, v in co["paths"].items() if isinstance(v, list)]
        return cfg

    def tsconfig_for(self, file: str) -> TsConfig | None:
        d = posixpath.dirname(file)
        while True:
            for name in ("tsconfig.json", "jsconfig.json"):
                cand = posixpath.join(d, name) if d else name
                if cand in self.files:
                    if cand not in self._ts:
                        self._ts[cand] = self._load_tsconfig(cand)
                    return self._ts[cand]
            if d == "":
                return None
            d = posixpath.dirname(d)

    # ---- js ------------------------------------------------------------------------------------------------
    def _js_file(self, path: str | None) -> str | None:
        if path is None:
            return None
        if path in self.files:
            return path
        cands = [path + e for e in JS_EXTS]
        stem, ext = posixpath.splitext(path)
        cands += [stem + e for e in _SWAP.get(ext, ())]
        for c in cands:
            if c in self.files:
                return c
        if path in self.dirs:
            pj = posixpath.join(path, "package.json") if path else "package.json"
            if pj in self.files:
                data = self._json(pj)
                if isinstance(data, dict):
                    for key in ("module", "main"):
                        if isinstance(data.get(key), str):
                            hit = self._js_file(_join(path, data[key]))
                            if hit and hit != path:
                                return hit
            for n in INDEX_NAMES:
                c = posixpath.join(path, n) if path else n
                if c in self.files:
                    return c
        return None

    def _package_entry(self, pkg_dir: str) -> str:
        pj = self._json(posixpath.join(pkg_dir, "package.json") if pkg_dir else "package.json") or {}
        cands: list[str] = []

        def first_str(x):
            if isinstance(x, str):
                return x
            if isinstance(x, dict):
                for k in ("types", "import", "default", "require", "module"):
                    if k in x and (r := first_str(x[k])):
                        return r
            return None
        exp = pj.get("exports")
        if isinstance(exp, dict):
            exp = exp.get(".", exp)
        for v in (first_str(exp), pj.get("module"), pj.get("main"), pj.get("source"), pj.get("types")):
            if isinstance(v, str):
                cands.append(v)
        cands += ["src/index", "index"]
        for c in cands:
            hit = self._js_file(_join(pkg_dir, c))
            if hit:
                return hit
        return pkg_dir

    def resolve_js(self, spec: str | None, from_file: str) -> Resolution:
        if spec is None:
            return Resolution("unknown", None, "dynamic", "non-literal import argument")
        if spec.startswith(("node:", "http:", "https:", "data:")):
            return Resolution("external", None, "builtin_or_url")
        if spec.startswith("."):
            hit = self._js_file(_join(posixpath.dirname(from_file), spec))
            return (Resolution("internal", hit, "relative") if hit
                    else Resolution("unknown", None, "relative", "relative import does not resolve to a repo file"))
        if spec.startswith("/"):
            return Resolution("unknown", None, "absolute_path", "absolute filesystem path")
        cfg = self.tsconfig_for(from_file)
        if cfg is not None:
            best = None
            for pat, targets, base in cfg.paths:
                star = pat.find("*")
                if star < 0:
                    ok, rest = spec == pat, ""
                else:
                    pre, post = pat[:star], pat[star + 1:]
                    ok = spec.startswith(pre) and spec.endswith(post) and len(spec) >= len(pre) + len(post)
                    rest = spec[len(pre):len(spec) - len(post)] if ok else ""
                if ok and (best is None or len(pat) > len(best[0])):
                    best = (pat, targets, base, rest)
            if best:
                pat, targets, base, rest = best
                for t in targets:
                    hit = self._js_file(_join(base, t.replace("*", rest)))
                    if hit:
                        return Resolution("internal", hit, "alias", f"paths {pat!r}")
                return Resolution("unknown", None, "alias", f"paths {pat!r} matched but no target exists in the repo")
            if cfg.base_url is not None:
                hit = self._js_file(_join(cfg.base_url, spec))
                if hit:
                    return Resolution("internal", hit, "baseurl")
        for name in sorted(self.js_workspaces, key=len, reverse=True):
            if spec == name or spec.startswith(name + "/"):
                pkg = self.js_workspaces[name]
                if spec == name:
                    return Resolution("internal", self._package_entry(pkg), "workspace", name)
                hit = self._js_file(_join(pkg, spec[len(name) + 1:]))
                return (Resolution("internal", hit, "workspace", name) if hit else
                        Resolution("unknown", None, "workspace", f"workspace package {name} has no {spec[len(name) + 1:]!r}"))
        return Resolution("external", None, "not_in_repo")

    # ---- python --------------------------------------------------------------------------------------------
    def _py_find(self, path: str | None) -> str | None:
        if path is None or path == "":
            return None
        if path + ".py" in self.files:
            return path + ".py"
        if path + "/__init__.py" in self.files:
            return path + "/__init__.py"
        return path if path in self.py_dirs else None

    def py_import_roots(self, file: str) -> list[tuple[str, str]]:
        roots: list[tuple[str, str]] = []
        d = posixpath.dirname(file)
        while True:
            src = posixpath.join(d, "src") if d else "src"
            if src in self.dirs:
                roots.append((src, "src"))
            if d == "":
                roots.append(("", "root"))
                break
            if posixpath.join(d, "__init__.py") not in self.files:
                roots.append((d, "ancestor_root"))
            d = posixpath.dirname(d)
        roots += [(r, "workspace") for r in self.py_roots]
        seen, out = set(), []
        for r in roots:
            if r[0] not in seen:
                seen.add(r[0])
                out.append(r)
        return out

    def resolve_python(self, module: str | None, from_file: str, imported: str | None = None) -> Resolution:
        if module is None:
            return Resolution("unknown", None, "dynamic", "non-literal import argument")
        level = len(module) - len(module.lstrip("."))
        rest = module[level:]
        parts = rest.split(".") if rest else []
        if level:
            base = posixpath.dirname(from_file)
            for _ in range(level - 1):
                if base == "":
                    return Resolution("unknown", None, "relative", "relative import climbs above the repo root")
                base = posixpath.dirname(base)
            target = _join(base, *parts) if (base or parts) else ""
            if target is None:
                return Resolution("unknown", None, "relative", "relative import leaves the repo")
            if parts:
                hit = self._py_find(target)
            else:                    # `from . import x`: the package directory itself
                init = posixpath.join(target, "__init__.py") if target else "__init__.py"
                hit = init if init in self.files else (target if (target in self.py_dirs or target == "") else None)
            if hit is None:
                return Resolution("unknown", None, "relative", "relative import does not resolve to a repo module")
            return Resolution("internal", self._refine(hit, target, imported), "relative")
        roots = self.py_import_roots(from_file)
        for root, how in roots:
            target = _join(root, *parts)
            hit = self._py_find(target)
            if hit:
                return Resolution("internal", self._refine(hit, target, imported), how)
        top = parts[0]
        for root, how in roots:
            if self._py_find(_join(root, top)):
                return Resolution("unknown", None, how, f"package {top!r} is in the repo but {module!r} is not")
        return Resolution("external", None, "not_in_repo")

    def _refine(self, hit: str, target: str, imported: str | None) -> str:
        """`from pkg import mod`: if `mod` is a submodule of pkg, the name points at it."""
        if imported and imported != "*":
            sub = self._py_find(_join(target, imported)) if target else self._py_find(imported)
            if sub:
                return sub
        return hit

    # ---- go ------------------------------------------------------------------------------------------------
    def resolve_go(self, spec: str, from_file: str = "") -> Resolution:
        for mod, d, ws in self.go_modules:
            if spec == mod or spec.startswith(mod + "/"):
                sub = _join(d, spec[len(mod) + 1:]) if spec != mod else d
                if sub is not None and sub in self.dirs:
                    return Resolution("internal", sub, "workspace" if ws else "go.mod", mod)
                return Resolution("unknown", None, "go.mod", f"module {mod} is in the repo but has no {spec!r}")
        return Resolution("external", None, "not_in_repo")

    def resolve(self, language: str, module: str | None, from_file: str, imported: str | None = None) -> Resolution:
        if language == "python":
            return self.resolve_python(module, from_file, imported)
        if language == "go":
            return self.resolve_go(module or "", from_file)
        return self.resolve_js(module, from_file)
