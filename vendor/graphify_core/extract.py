# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extract.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: only symbols reachable from the wave-A entry points (Python, JS/TS/TSX); _DISPATCH shrunk to those suffixes.

from __future__ import annotations

import hashlib
import os
import posixpath
import re
import sys
import textwrap
from bisect import bisect_right
from dataclasses import field
from pathlib import Path
from typing import Any, Callable
from .cargo_introspect import package_name
from .security import redact_secrets
from .rcfile import effective_suffix
from .engine import _js_import_is_type_only, PYTEST_FIXTURE_UNTYPED, _extract_generic
from .base import _LANGUAGE_BUILTIN_GLOBALS, _make_id, _read_source_bytes, _read_source_text, _read_text, set_active_scan_root
from .ids import _file_stem
from .csharp import _is_cs_file, _is_dotnet_source_file
from .sql import _norm_ident as _sql_norm_ident
from .models import LanguageConfig
from .resolution import _is_python_package_dir, _is_type_like_definition, _load_tsconfig_aliases, _load_tsconfig_base_url, _resolve_js_import_target, _resolve_js_module_path, _probe_python_module_candidate, _PYTHON_STDLIB_MODULE_NAMES, _resolve_python_module_path, _resolve_python_namespace_dir, _resolve_tsconfig_alias


_RECURSION_LIMIT = 10_000


def _raise_recursion_limit() -> None:
    if sys.getrecursionlimit() < _RECURSION_LIMIT:
        sys.setrecursionlimit(_RECURSION_LIMIT)


def _redact_rationale_labels(result: dict) -> dict:
    """Redact credential shapes from every rationale node label.

    Rationale labels are free text copied out of comments and docstrings, so
    this runs on every extractor's output (before it is cached) rather than
    relying on each language extractor to call ``redact_secrets`` itself.
    """
    for node in result.get("nodes") or ():
        label = node.get("label")
        if node.get("file_type") == "rationale" and isinstance(label, str):
            node["label"] = redact_secrets(label)
    return result


def _safe_extract(
    extractor: Callable, path: Path, *, scan_root: Path | None = None
) -> dict:
    try:
        if extractor is extract_python:
            return _redact_rationale_labels(extractor(path, root=scan_root))
        return _redact_rationale_labels(extractor(path))
    except RecursionError:
        print(f"  warning: skipped {path} (recursion limit exceeded)", file=sys.stderr, flush=True)
        return {"nodes": [], "edges": [], "error": "recursion_limit_exceeded"}
    except Exception as e:
        if os.environ.get("GRAPHIFY_DEBUG"):
            import traceback
            traceback.print_exc(file=sys.stderr)
        print(f"  warning: skipped {path} ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return {"nodes": [], "edges": [], "error": f"{type(e).__name__}: {e}"}


def _file_node_id(rel_path: Path) -> str:
    """File-level node ID matching the skill.md spec: ``{parent_dir}_{stem}`` —
    one parent directory level, no extension. ``rel_path`` MUST be relative to
    the project root so top-level files collapse to a bare stem (``setup.py`` ->
    ``setup``) instead of picking up the root directory name. This must equal the
    ID semantic subagents generate, or AST and semantic extraction split a file
    into two disconnected ghost nodes (#1033)."""
    return _make_id(_file_stem(rel_path))


def _python_absolute_import_alias_files(paths, root) -> tuple[dict[str, set[str]], set[str]]:
    """Map importable absolute module ids to their scanned file paths.

    A file can be importable from more than one sys.path root inside the scan
    root (for example ``a/src/pkg/mod.py`` as either ``pkg.mod`` or
    ``src.pkg.mod``). Probe each in-root, non-package ancestor the same way the
    shared resolver does. Keeping every candidate lets the extraction passes
    fail closed when the same absolute module name identifies multiple files.
    """
    try:
        root = Path(root).resolve()
    except OSError:
        root = Path(root)

    package_dirs: dict[Path, bool] = {}

    def _is_package(path: Path) -> bool:
        if path not in package_dirs:
            package_dirs[path] = (path / "__init__.py").is_file()
        return package_dirs[path]

    aliases: dict[str, set[str]] = {}
    scan_root_aliases: set[str] = set()
    for raw_path in paths:
        p = Path(raw_path)
        if p.suffix.lower() != ".py":
            # _resolve_python_module_path probes .py, not a lone .pyi file.
            continue
        try:
            p = p.resolve()
            rel = p.relative_to(root)
        except (ValueError, OSError, RuntimeError):
            continue

        module_path = p.parent if p.name == "__init__.py" else p.with_suffix("")
        candidate_roots = [root]
        for ancestor in p.parents:
            if ancestor == root:
                break
            try:
                ancestor.relative_to(root)
            except ValueError:
                break
            if not _is_package(ancestor):
                candidate_roots.append(ancestor)

        for candidate_root in candidate_roots:
            try:
                module_rel = module_path.relative_to(candidate_root)
            except ValueError:
                continue
            if not module_rel.parts or not all(part.isidentifier() for part in module_rel.parts):
                continue
            module_name = ".".join(module_rel.parts)
            candidate = candidate_root.joinpath(*module_rel.parts)
            try:
                hit = _probe_python_module_candidate(candidate)
                if hit is None or hit.resolve() != p:
                    continue
            except (OSError, RuntimeError):
                continue
            module_id = _make_id(module_name)
            aliases.setdefault(module_id, set()).add(str(p))
            if candidate_root == root:
                # The shared resolver probes the scan root before importer
                # ancestors. A unique root hit is therefore authoritative even
                # if a nested, independently importable tree has the same name.
                scan_root_aliases.add(module_id)
    return aliases, scan_root_aliases


def _suppress_ambiguous_python_imports(
    edges: list[dict],
    nodes: list[dict],
    raw_calls: list[dict],
    ambiguous_modules: set[str],
    module_alias_files: dict[str, set[str]],
    root: Path,
) -> None:
    """Keep ambiguous Python imports dangling instead of choosing one file.

    The transient module name is also consumed by the symbol-level resolvers;
    removing it here prevents a direct file edge and any later inferred symbol
    or call edge from binding to an arbitrary same-named package. A plain
    ``import helper`` resolved to a scanned loose sibling in the importer's own
    non-package directory is an exception: that directory-local target is
    unambiguous even when another loose directory has its own ``helper.py``.
    """
    node_ids = {n.get("id") for n in nodes if isinstance(n, dict)}
    ambiguous_bindings_by_file: dict[str, set[str]] = {}
    ambiguous_all_call_files: set[str] = set()

    def _is_resolved_loose_sibling(edge: dict, module_id: str) -> bool:
        """Trust only a concrete, scanned same-directory target for a bare import."""
        target_file = edge.get("target_file")
        source_file = edge.get("source_file")
        if not target_file or not source_file:
            return False
        candidates = module_alias_files.get(module_id, set())
        if not candidates:
            return False
        try:
            source_path = Path(source_file)
            if not source_path.is_absolute():
                source_path = root / source_path
            source_path = source_path.resolve()
            target_path = Path(target_file).resolve()
            if target_path.parent != source_path.parent:
                return False
            if (source_path.parent / "__init__.py").is_file() or (
                source_path.parent / "__init__.pyi"
            ).is_file():
                return False
            return any(Path(candidate).resolve() == target_path for candidate in candidates)
        except (OSError, RuntimeError):
            return False

    def _root_relative_source_file(source_file: str) -> str:
        """Scan-root-relative POSIX form of ``source_file`` for id hashing."""
        if not source_file:
            return ""
        path = Path(source_file)
        if not path.is_absolute():
            return path.as_posix()
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            pass
        try:
            return path.resolve().relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):
            pass
        try:
            return os.path.relpath(str(path), str(root)).replace("\\", "/")
        except ValueError:
            return path.name  # different Windows drive: no relative path

    kept_edges: list[dict] = []
    for edge in edges:
        if not isinstance(edge, dict):
            kept_edges.append(edge)
            continue
        module_name = edge.pop("_python_import_module", None)
        bindings = edge.pop("_python_import_bindings", [])
        is_module_binding = edge.pop("_python_import_module_binding", False)
        if is_module_binding is True:
            edge["_python_plain_import"] = True
        marker_only = edge.pop("_python_import_marker_only", False)
        if not module_name:
            if not marker_only:
                kept_edges.append(edge)
            continue
        if not marker_only and edge.get("relation") not in ("imports", "imports_from"):
            kept_edges.append(edge)
            continue
        module_id = _make_id(module_name)
        module_is_ambiguous = module_id in ambiguous_modules
        if (
            module_is_ambiguous
            and is_module_binding
            and "." not in module_name
            and _is_resolved_loose_sibling(edge, module_id)
        ):
            module_is_ambiguous = False
        if is_module_binding:
            if module_is_ambiguous:
                ambiguous_bindings_by_file.setdefault(
                    str(edge.get("source_file", "")), set()
                ).update(local for _, local in bindings)
        else:
            for imported, local in bindings:
                if imported == "*":
                    module_prefix = _make_id(module_name) + "_"
                    if (
                        module_is_ambiguous
                        or any(name.startswith(module_prefix) for name in ambiguous_modules)
                    ):
                        ambiguous_all_call_files.add(
                            str(edge.get("source_file", ""))
                        )
                    continue
                if (
                    module_is_ambiguous
                    or _make_id(f"{module_name}.{imported}") in ambiguous_modules
                ):
                    ambiguous_bindings_by_file.setdefault(
                        str(edge.get("source_file", "")), set()
                    ).add(local)
        if marker_only:
            continue
        if not module_is_ambiguous:
            kept_edges.append(edge)
            continue
        # A raw dotted alias could itself belong to an unrelated real node. Use
        # a stable, node-less id so the graph builder drops the unresolved edge
        # instead of fabricating a link to that node. The id is hashed only
        # from checkout-independent material: at this point source_file and the
        # importer's node id still embed the absolute scan root, so the same
        # commit built in two directories would mint different ids (#5044).
        # The root-relative file, the import's location and the module name
        # already identify the import site uniquely.
        identity = "\0".join((
            str(module_name),
            _root_relative_source_file(str(edge.get("source_file", ""))),
            str(edge.get("source_location", "")),
        ))
        target = _make_id(f"ambiguous_python_import_{hashlib.sha1(identity.encode()).hexdigest()[:12]}")
        while target in node_ids:
            target += "_"
        edge["target"] = target
        edge.pop("target_file", None)
        kept_edges.append(edge)

    edges[:] = kept_edges

    for raw_call in raw_calls:
        source_file = str(raw_call.get("source_file", ""))
        if source_file in ambiguous_all_call_files:
            raw_call["_ambiguous_python_import"] = True
            continue
        bindings = ambiguous_bindings_by_file.get(source_file)
        if not bindings:
            continue
        callee = str(raw_call.get("callee", ""))
        receiver = str(raw_call.get("receiver", ""))
        receiver_root = receiver.split(".", 1)[0]
        if callee in bindings or receiver_root in bindings:
            raw_call["_ambiguous_python_import"] = True


def _namespace_src_module_parts(parts: tuple[str, ...]) -> tuple[str, ...] | None:
    """Module path of a file in a PEP 420 namespace package under a `src/` root.

    `parts` is the file's path relative to the scan root. Returns the parts after
    the nearest `src` directory when the module sits at least one directory below
    it (`airflow/sql/hooks/sql.py`), else None. A loose `src/helpers.py` is left
    alone: its bare name is as likely a third-party import. So is a namespace
    named like a stdlib module, which a bare import means first (#4261)."""
    dirs = parts[:-1]
    if "src" not in dirs:
        return None
    after = parts[len(dirs) - dirs[::-1].index("src"):]
    if len(after) < 2 or after[0] in _PYTHON_STDLIB_MODULE_NAMES:
        return None
    return after


def _repoint_python_package_imports(paths, all_nodes, all_edges, root) -> None:
    """Repoint Python absolute-import edges to the real file node under a nested
    (e.g. ``src/``) package root (#2072).

    Absolute imports target an id derived from the dotted module path
    (``_make_id('pkg.mod')`` -> ``pkg_mod``), but file-node ids are
    scan-root-relative (``src_pkg_mod`` when the code lives under ``src/``), so
    the edge dangles and is silently dropped — the graph loses most ``imports``
    edges purely because of where the scan started. Build an alias map from the
    dotted-module id to the real file-node id by detecting each ``.py`` file's
    package root (the contiguous run of ancestor dirs carrying a Python initializer)
    and rewrite matching ``imports``/``imports_from`` edge targets. Guards: never
    shadow an existing node id, and drop an alias claimed by more than one file
    (ambiguous -> leave dangling, as before). Files whose package root IS the
    scan root are skipped (ids already coincide)."""
    try:
        root = Path(root).resolve()
    except OSError:
        root = Path(root)
    node_ids = {n.get("id") for n in all_nodes if isinstance(n, dict)}
    alias_to_files: dict[str, set[str]] = {}
    for p in paths:
        if effective_suffix(p).lower() not in (".py", ".pyi"):
            continue
        try:
            rel = Path(p).resolve().relative_to(root)
        except (ValueError, OSError):
            continue
        parts = rel.parts
        if len(parts) < 2:
            continue  # top-level file: scan-root-relative id already matches
        d = Path(p).resolve().parent
        levels = 0
        # Bounded by the number of dirs between the file and the scan root, so a
        # pathological `/__init__.py` chain can't loop forever.
        while levels < len(parts) - 1 and _is_python_package_dir(d):
            levels += 1
            d = d.parent
        if levels == 0:
            # No initializer above the file: a PEP 420 namespace package, or a
            # loose module. Under a `src/` layout the import root is that `src/`,
            # so `pkgsql/src/airflow/sql/hooks/sql.py` is `airflow.sql.hooks.sql`
            # even though no directory carries an `__init__.py`. Without this a
            # monorepo of namespace distributions dropped every cross-distribution
            # import, and with it inherited `self.method()` calls.
            mod_parts = _namespace_src_module_parts(parts)
            if mod_parts is None:
                continue  # loose module, not under a src/ root
        else:
            mod_parts = parts[-(levels + 1):]  # package dirs + the file itself
        if len(mod_parts) == len(parts):
            continue  # package root == scan root: file-node id already coincides
        file_node = _file_node_id(rel)
        alias = _make_id(str(Path(*mod_parts).with_suffix("")))
        alias_to_files.setdefault(alias, set()).add(file_node)
        if (
            p.stem == "__init__"
            and effective_suffix(p) in (".py", ".pyi")
            and len(mod_parts) > 1
        ):
            # `import pkg` / `from pkg import x` targets the package-dir id.
            pkg_alias = _make_id(str(Path(*mod_parts[:-1])))
            alias_to_files.setdefault(pkg_alias, set()).add(file_node)
    alias_map = {
        a: next(iter(fs))
        for a, fs in alias_to_files.items()
        if len(fs) == 1 and a not in node_ids
    }
    if not alias_map:
        return
    for e in all_edges:
        # Only repoint edges emitted from a Python file: a non-Python import edge
        # (e.g. C# `using Pkg.Mod;`, Java/Go dotted imports) can have a dangling
        # target string that coincides with a Python alias, and repointing it
        # would fabricate a cross-language import edge (#2072 review).
        if (
            isinstance(e, dict)
            and e.get("relation") in ("imports", "imports_from")
            and effective_suffix(str(e.get("source_file", ""))).lower() in (".py", ".pyi")
        ):
            tgt = e.get("target")
            if tgt in alias_map:
                e["target"] = alias_map[tgt]


def _repoint_python_sibling_imports(paths, all_nodes, all_edges, root) -> None:
    """Repoint Python sibling-import edges to the real file node in directories
    without a Python package initializer (#3430).

    When a Python file below the scan root lives in a non-package directory
    (no package initializer in its immediate parent), plain imports of same-directory
    modules (e.g. `scripts/main.py: import greeter`) target a bare name (`greeter`),
    while the real file node is scan-root-relative (`scripts_greeter`). Because
    the directory is not a package, `_repoint_python_package_imports` skips it
    (levels == 0), leaving the edge dangling and causing downstream member calls
    (`greeter.greet()`) to be dropped.

    This pass is strictly importer-directory-local:
    - Only applies when the importing file's parent directory has no package initializer.
    - Resolves only to unambiguous same-directory candidate modules in the scanned corpus.
    - Never builds a global alias map and never searches outside the importer's directory.
    - Preserves local aliases (e.g. `import greeter as g`).
    """
    try:
        root = Path(root).resolve()
    except OSError:
        root = Path(root)

    node_ids = {n.get("id") for n in all_nodes if isinstance(n, dict)}

    # Index corpus modules by directory for non-package directories only.
    # dir_path -> {module_name_id: set_of_file_node_ids}
    dir_siblings: dict[Path, dict[str, set[str]]] = {}
    for p in paths:
        if effective_suffix(p).lower() not in (".py", ".pyi"):
            continue
        try:
            p_res = Path(p).resolve()
            rel = p_res.relative_to(root)
        except (ValueError, OSError):
            continue

        file_node = _file_node_id(rel)
        if file_node not in node_ids:
            continue

        if p_res.stem == "__init__" and effective_suffix(p_res) in (".py", ".pyi"):
            # Sibling package directory inside parent_dir (parent_dir / subpkg / __init__.py)
            pkg_dir = p_res.parent
            parent_dir = pkg_dir.parent
            # A loose package named like a stdlib module (e.g. `logging/`) must not
            # capture a bare `import logging`, which means the stdlib module (#4261).
            if pkg_dir.name in _PYTHON_STDLIB_MODULE_NAMES:
                continue
            if not _is_python_package_dir(parent_dir, (".py", ".pyi")):
                mod_key = _make_id(pkg_dir.name)
                dir_siblings.setdefault(parent_dir, {}).setdefault(mod_key, set()).add(file_node)
            continue

        d = p_res.parent
        # PEP 328 guard: if the directory is a package, implicit relative imports
        # are forbidden in Python 3. Do not index packages as loose sibling directories.
        if _is_python_package_dir(d, (".py", ".pyi")):
            continue

        # A loose module named like a stdlib module (e.g. `logging.py`) must not
        # capture a bare `import logging`, which means the stdlib module (#4261).
        if p_res.stem in _PYTHON_STDLIB_MODULE_NAMES:
            continue

        mod_key = _make_id(p_res.stem)
        dir_siblings.setdefault(d, {}).setdefault(mod_key, set()).add(file_node)

    # Require an unambiguous single candidate per module name in that directory.
    dir_alias_map: dict[Path, dict[str, str]] = {
        d: {
            mod: next(iter(fns))
            for mod, fns in mod_map.items()
            if len(fns) == 1
        }
        for d, mod_map in dir_siblings.items()
    }

    if not dir_alias_map:
        return

    for e in all_edges:
        if not (
            isinstance(e, dict)
            and e.get("relation") in ("imports", "imports_from")
            and effective_suffix(str(e.get("source_file", ""))).lower() in (".py", ".pyi")
        ):
            continue

        sf = e.get("source_file")
        if not sf:
            continue
        try:
            sf_path = Path(sf)
            if not sf_path.is_absolute():
                sf_path = (root / sf_path).resolve()
            else:
                sf_path = sf_path.resolve()
        except OSError:
            continue

        imp_dir = sf_path.parent
        aliases = dir_alias_map.get(imp_dir)
        if not aliases:
            continue

        tgt = e.get("target")
        if tgt in aliases:
            repointed = aliases[tgt]
            if repointed != e.get("source"):
                e["target"] = repointed


def _repoint_python_sys_path_imports(per_file, all_nodes, all_edges, root) -> None:
    """Repoint Python plain-import edges targeting modules in directories dynamically
    added to sys.path via sys.path.insert / sys.path.append (#5253).

    When a script in a subdirectory (e.g. `src/skills/s/scripts/c.py`) adds another
    non-package directory to sys.path (`sys.path.insert(0, '../../bin')`), a subsequent
    plain import (`import b`) resolves at runtime to `src/bin/b.py`. Repointing the
    import edge here to the canonical file node ID ensures downstream member calls
    (`b.f()`) bind to the function node (`b.f`) in `_resolve_python_member_calls`,
    preventing callers from collapsing onto the file node itself.
    """
    if not per_file or not any(r and r.get("_python_sys_path_entries") for r in per_file):
        return

    node_ids = {n.get("id") for n in all_nodes if isinstance(n, dict)}
    file_node_by_path: dict[Path, str] = {}
    for n in all_nodes:
        if not isinstance(n, dict):
            continue
        sf = n.get("source_file") or ""
        if not sf or effective_suffix(sf).lower() not in (".py", ".pyi"):
            continue
        nid = n.get("id")
        if not isinstance(nid, str):
            continue
        lbl = str(n.get("label", ""))
        rel_name = Path(sf).name
        if lbl != rel_name:
            continue
        try:
            p = Path(sf)
            if not p.is_absolute():
                p = (root / p).resolve()
            else:
                p = p.resolve()
            file_node_by_path[p] = nid
        except (ValueError, OSError):
            continue

    try:
        root_path = Path(root).resolve()
    except OSError:
        root_path = Path(root)

    for r in per_file:
        if not r or not r.get("_python_sys_path_entries"):
            continue
        sf = ""
        for n in r.get("nodes", []):
            if n.get("source_file"):
                sf = str(n["source_file"])
                break
        if not sf:
            continue
        try:
            sf_p = Path(sf)
            if not sf_p.is_absolute():
                sf_p = (root_path / sf_p).resolve()
            else:
                sf_p = sf_p.resolve()
        except OSError:
            continue

        file_dir = sf_p.parent
        target_dirs: list[Path] = []
        for entry in r["_python_sys_path_entries"]:
            curr = file_dir
            while True:
                try:
                    cand_dir = (curr / entry).resolve()
                    if cand_dir.is_dir() and cand_dir not in target_dirs:
                        target_dirs.append(cand_dir)
                except OSError:
                    pass
                if curr == root_path or curr == curr.parent:
                    break
                curr = curr.parent
            try:
                cand_dir = (root_path / entry).resolve()
                if cand_dir.is_dir() and cand_dir not in target_dirs:
                    target_dirs.append(cand_dir)
            except OSError:
                pass

        if not target_dirs:
            continue

        for e in all_edges:
            if not (
                isinstance(e, dict)
                and e.get("relation") in ("imports", "imports_from")
                and str(e.get("source_file", "")) == sf
            ):
                continue
            tgt = e.get("target")
            if tgt in node_ids:
                continue
            if not isinstance(tgt, str):
                continue
            if tgt in _PYTHON_STDLIB_MODULE_NAMES:
                continue

            hits = set()
            for td in target_dirs:
                py_cand = td / f"{tgt}.py"
                pyi_cand = td / f"{tgt}.pyi"
                pkg_cand = td / tgt / "__init__.py"
                hit_nid = (
                    file_node_by_path.get(py_cand)
                    or file_node_by_path.get(pyi_cand)
                    or file_node_by_path.get(pkg_cand)
                )
                if hit_nid is not None and hit_nid != e.get("source"):
                    hits.add(hit_nid)
            if len(hits) == 1:
                e["target"] = next(iter(hits))


def _python_import_bindings(node, source: bytes) -> list[tuple[str, str]]:
    """Return (imported name, local binding) pairs from a Python import node."""
    bindings: list[tuple[str, str]] = []
    past_import = False
    for child in node.children:
        if child.type == "import":
            past_import = True
            continue
        if not past_import:
            continue
        if child.type == "dotted_name":
            imported = _read_text(child, source)
            bindings.append((imported, imported.split(".")[-1]))
        elif child.type == "aliased_import":
            name_node = child.child_by_field_name("name")
            alias_node = child.child_by_field_name("alias")
            if name_node is None:
                continue
            imported = _read_text(name_node, source)
            local = _read_text(alias_node, source) if alias_node is not None else imported.split(".")[-1]
            bindings.append((imported, local))
        elif child.type == "wildcard_import":
            bindings.append(("*", "*"))
    return bindings


def _missing_relative_module_name(attempted: Path, root: Path, raw: str) -> str:
    """Dotted module name, relative to ``root``, of an unresolved relative import.

    ``attempted`` is the file the import would have named (``pkg/missing.py`` or
    ``pkg/__init__.py``). Falls back to ``ref:`` + the raw specifier when the
    import climbs above the scan root, so the id never carries an absolute path.
    """
    try:
        rel = attempted.relative_to(root)
    except ValueError:
        return f"ref:{raw}"
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts else f"ref:{raw}"


def _python_under_type_checking(node, source: bytes) -> bool:
    """True when ``node`` sits in the body of an ``if TYPE_CHECKING:`` block.

    Matches ``TYPE_CHECKING`` and ``<module>.TYPE_CHECKING`` (``typing.``,
    ``t.``, ``typing_extensions.``). Only the guarded body counts: the
    ``else:`` branch of the same ``if`` runs at import time, and so does the
    body of ``if not TYPE_CHECKING:``.
    """
    child, parent = node, node.parent
    while parent is not None:
        if (
            parent.type in ("if_statement", "elif_clause")
            and parent.child_by_field_name("consequence") == child
        ):
            cond = parent.child_by_field_name("condition")
            if cond is not None and cond.type == "attribute":
                cond = cond.child_by_field_name("attribute")
            if (
                cond is not None
                and cond.type == "identifier"
                and _read_text(cond, source) == "TYPE_CHECKING"
            ):
                return True
        child, parent = parent, parent.parent
    return False


def _import_python(
    node, source: bytes, file_nid: str, stem: str, edges: list, str_path: str,
    scope_stack: list[str] | None = None, scan_root: Path | None = None,
) -> None:
    t = node.type
    current_path = Path(str_path)
    try:
        current_path = current_path.resolve()
    except OSError:
        pass
    root = Path(scan_root) if scan_root is not None else current_path.parent
    try:
        root = root.resolve()
    except OSError:
        pass
    # Imports under `if TYPE_CHECKING:` never run, so they are stamped `type_only`
    # like TS `import type`: find_import_cycles skips them, the edge stays (#3159).
    type_only = _python_under_type_checking(node, source)
    if t == "import_statement":
        for child in node.children:
            if child.type in ("dotted_name", "aliased_import"):
                raw = _read_text(child, source)
                raw_module, _, raw_alias = raw.partition(" as ")
                module_name = raw_module.strip().lstrip(".")
                local_binding = raw_alias.strip() if raw_alias else module_name.split(".")[0]
                target_path = _resolve_python_module_path(
                    module_name, current_path, root, level=0
                )
                # Keep the target-file stamp even for a nested sys.path root so
                # incremental extraction can canonicalize imports whose target
                # is not in this batch. The corpus-wide ambiguity guard runs
                # before symbol resolution and clears this edge when another
                # scanned file claims the same absolute module name.
                if target_path is not None:
                    try:
                        if target_path.resolve() == current_path:
                            target_path = None
                    except OSError:
                        pass
                tgt_nid = (
                    _make_id(str(target_path))
                    if target_path is not None
                    else _make_id(module_name)
                )
                edge = {
                    "source": file_nid,
                    "target": tgt_nid,
                    "relation": "imports",
                    "context": "import",
                    "confidence": "EXTRACTED",
                    "source_file": str_path,
                    "source_location": f"L{node.start_point[0] + 1}",
                    "weight": 1.0,
                    "_python_import_module": module_name,
                    "_python_import_bindings": [(module_name, local_binding)],
                    "_python_import_module_binding": True,
                }
                if target_path is not None:
                    edge["target_file"] = str(target_path)
                if raw_alias:
                    # `import pkg.mod as alias` binds the local name `alias`, not
                    # `mod`'s own stem, to the module -- stash it so the cross-file
                    # member-call resolver can match `alias.func()` against this
                    # edge instead of dropping it (#2082).
                    edge["local_alias"] = raw_alias.strip()
                if type_only:
                    edge["type_only"] = True
                edges.append(edge)
    elif t == "import_from_statement":
        module_node = node.child_by_field_name("module_name")
        if module_node:
            raw = _read_text(module_node, source)
            target_path: "Path | None" = None
            if raw.startswith("."):
                # Relative import - resolve to full path so IDs match file node IDs
                dots = len(raw) - len(raw.lstrip("."))
                module_name = raw.lstrip(".")
                target_path = _resolve_python_module_path(
                    module_name, current_path, root, level=dots
                )
                missing = False
                if target_path is None:
                    base = current_path.parent
                    for _ in range(dots - 1):
                        base = base.parent
                    rel = (module_name.replace(".", "/") + ".py") if module_name else "__init__.py"
                    target_path = base / rel
                    missing = not target_path.is_file()
                if missing:
                    # No file behind the import: minting the id from the
                    # attempted absolute path bakes the checkout location (and
                    # OS username) into the graph, and the root-relative id
                    # remap never rewrites it. Use the dotted module name
                    # relative to the scan root, the id an unresolved absolute
                    # import of the same module already gets.
                    tgt_nid = _make_id(_missing_relative_module_name(target_path, root, raw))
                else:
                    tgt_nid = _make_id(str(target_path))
            else:
                # Use the shared scan-root-aware resolver for absolute imports.
                # It stops at the corpus boundary and handles package roots the
                # same way as symbol resolution. A namespace package has no file
                # node of its own; the corpus pass will emit edges to any
                # imported submodules that exist on disk.
                target_path = _resolve_python_module_path(raw, current_path, root, level=0)
                if target_path is None and _resolve_python_namespace_dir(
                    raw, current_path, root, level=0
                ) is not None:
                    # Namespace packages have no file node for the named
                    # package, but their imported names can still bind to
                    # ambiguous submodules. Carry a private marker so the
                    # corpus-wide guard can suppress false symbol/call edges;
                    # it is removed before any graph resolver sees the edges.
                    edges.append({
                        "source": file_nid,
                        "target": "",
                        "relation": "_python_import_marker",
                        "source_file": str_path,
                        "_python_import_module": raw,
                        "_python_import_bindings": _python_import_bindings(node, source),
                        "_python_import_marker_only": True,
                    })
                    return
                if target_path is not None:
                    try:
                        if target_path.resolve() == current_path:
                            # Do not turn an import of the current file into a
                            # self-loop.
                            target_path = None
                    except OSError:
                        pass
                tgt_nid = _make_id(str(target_path)) if target_path is not None else _make_id(raw)
            edge = {
                "source": file_nid,
                "target": tgt_nid,
                "relation": "imports_from",
                "context": "import",
                "confidence": "EXTRACTED",
                "source_file": str_path,
                "source_location": f"L{node.start_point[0] + 1}",
                "weight": 1.0,
            }
            if not raw.startswith("."):
                edge["_python_import_module"] = raw
                edge["_python_import_bindings"] = _python_import_bindings(node, source)
            # Stamp the resolved target file (mirroring _import_js, #1814) so
            # the #2169 remap pass can canonicalize this edge's target on an
            # incremental run where the target file itself is not in the
            # batch — without it the target keeps an absolute-path-derived id
            # that matches no node in the merged graph and dangles (#2213).
            # Existence-gated: a speculative import of a nonexistent sibling
            # must stay dangling, exactly as before. The stamp is transient
            # and popped before graph.json ships.
            if target_path is not None:
                try:
                    if target_path.is_file():
                        edge["target_file"] = str(target_path)
                except OSError:
                    pass
            if type_only:
                edge["type_only"] = True
            edges.append(edge)


def _import_js(node, source: bytes, file_nid: str, stem: str, edges: list, str_path: str, scope_stack: list[str] | None = None) -> None:
    is_reexport = node.type == "export_statement"
    # Only handle export_statement if it has a `from` clause (re-export).
    # Pure exports like `export const x = 1` or `export { localVar }` have no source module.
    if is_reexport:
        has_from = any(child.type == "from" or (_read_text(child, source) == "from") for child in node.children if child.type in ("from", "identifier"))
        if not has_from:
            return

    # `import type {...} from` / `export type {...} from` are erased by the
    # TypeScript compiler: no runtime emit, no module-graph edge. The
    # dependency is still real for "what references this type", so the edge is
    # stamped `type_only` rather than dropped, and Import Cycles excludes it
    # the way it already excludes deferred `import(...)` (#1241) - on the
    # reporter's corpus all 3 reported cycles closed only through these
    # (#3123). The grammar keeps `import type from './x'` (a default binding
    # NAMED type) distinct: there `type` sits inside the import_clause, not as
    # a bare keyword child of the statement. A mixed `import { type B, C }`
    # stays a runtime edge - C is a runtime import.
    is_type_only = any(
        child.type == "type" and not child.is_named for child in node.children
    )
    resolved_path: "Path | None" = None
    module_string = None
    for child in node.children:
        if child.type == "string":
            module_string = child
            break
        if child.type == "import_require_clause":
            # TS import-equals form: `import x = require("./m")`. The module
            # string sits inside the clause, not on the import_statement
            # itself, so the direct-child scan above never sees it.
            module_string = next(
                (sub for sub in child.children if sub.type == "string"), None
            )
            break
    if module_string is not None:
        raw = _read_text(module_string, source).strip("'\"` ")
        resolved = _resolve_js_import_target(raw, str_path)
        if resolved is not None:
            tgt_nid, resolved_path = resolved
            # `_resolve_js_import_path` returns the attempted path when no
            # local file exists. Static ES imports must treat that as unresolved
            # rather than minting a checkout-specific target ID (#2457).
            try:
                is_file = resolved_path is not None and resolved_path.is_file()
            except OSError:
                is_file = False
            if resolved_path is not None and not is_file:
                tgt_nid = _make_id("ref", raw)
                resolved_path = None
            edge = {
                "source": file_nid,
                "target": tgt_nid,
                "relation": "imports_from",
                "context": "re-export" if is_reexport else "import",
                "confidence": "EXTRACTED",
                "source_file": str_path,
                "source_location": f"L{node.start_point[0] + 1}",
                "weight": 1.0,
            }
            # Stamp the resolved target file so a same-basename cross-extension
            # sibling (foo.ts importing/re-exporting ./foo.mjs) keys its target salt
            # by the TARGET's file rather than the importer's. Both files collapse to
            # the base id `foo`; without this the salted lookup mis-points the target
            # back onto the importer's own variant, a phantom self-loop (#1814).
            if resolved_path is not None:
                edge["target_file"] = str(resolved_path)
            if is_type_only:
                edge["type_only"] = True
            edges.append(edge)

    # Emit symbol-level edges for named imports/re-exports from local/aliased files.
    # e.g. `import { Foo, type Bar } from './bar'` → file → Foo, file → Bar (EXTRACTED)
    # e.g. `export { Foo } from './bar'` → file → Foo (re_exports edge)
    # Uses the same _make_id(target_stem, name) key that _extract_generic emits when
    # defining the symbol, so these edges wire importers directly to existing symbol nodes.
    if resolved_path is not None:
        target_stem = _file_stem(resolved_path)
        line = node.start_point[0] + 1

        if is_reexport:
            # Handle: export { foo, bar } from './module'
            #         export { default as baz } from './module'
            for child in node.children:
                if child.type == "export_clause":
                    for spec in child.children:
                        if spec.type == "export_specifier":
                            # The exported name is the local name from the source module
                            name_node = spec.child_by_field_name("name")
                            if name_node:
                                sym = _read_text(name_node, source)
                                if sym == "default":
                                    continue  # skip default re-exports for ID matching
                                edges.append({
                                    **({"type_only": True} if is_type_only else {}),
                                    "source": file_nid,
                                    "target": _make_id(target_stem, sym),
                                    "relation": "re_exports",
                                    "context": "re-export",
                                    "confidence": "EXTRACTED",
                                    "source_file": str_path,
                                    "source_location": f"L{line}",
                                    "weight": 1.0,
                                    # Which file this symbol target was synthesized
                                    # from, so the id-remap post-pass can repoint a
                                    # target the candidates rewrite never learns —
                                    # a barrel defines no symbols (#1983). Transient,
                                    # stripped at build like the #1814 stamp.
                                    "target_file": str(resolved_path),
                                })
        else:
            # Handle: import { Foo, type Bar } from './bar'
            for child in node.children:
                if child.type == "import_clause":
                    for sub in child.children:
                        if sub.type == "named_imports":
                            for spec in sub.children:
                                if spec.type == "import_specifier":
                                    name_node = spec.child_by_field_name("name")
                                    if name_node:
                                        sym = _read_text(name_node, source)
                                        edges.append({
                                            "source": file_nid,
                                            "target": _make_id(target_stem, sym),
                                            "relation": "imports",
                                            "context": "import",
                                            "confidence": "EXTRACTED",
                                            "source_file": str_path,
                                            "source_location": f"L{line}",
                                            "weight": 1.0,
                                            # See the re_exports stamp above (#1983).
                                            "target_file": str(resolved_path),
                                        })


_PYTHON_CONFIG = LanguageConfig(
    ts_module="tree_sitter_python",
    class_types=frozenset({"class_definition"}),
    function_types=frozenset({"function_definition"}),
    import_types=frozenset({"import_statement", "import_from_statement"}),
    call_types=frozenset({"call"}),
    call_function_field="function",
    call_accessor_node_types=frozenset({"attribute"}),
    call_accessor_field="attribute",
    call_accessor_object_field="object",
    function_boundary_types=frozenset({"function_definition"}),
    import_handler=_import_python,
)

_JS_CONFIG = LanguageConfig(
    ts_module="tree_sitter_javascript",
    class_types=frozenset({"class_declaration"}),
    function_types=frozenset({"function_declaration", "generator_function_declaration", "method_definition"}),
    import_types=frozenset({"import_statement", "export_statement"}),
    call_types=frozenset({"call_expression", "new_expression", "jsx_opening_element", "jsx_self_closing_element"}),
    call_function_field="function",
    call_accessor_node_types=frozenset({"member_expression"}),
    call_accessor_field="property",
    call_accessor_object_field="object",
    # `function_expression` belongs here so UNTRACKED inline/nested expressions
    # reach walk_calls' existing closure handler, which already names the type
    # (`_JS_CLOSURE_TYPES`). Without it the gate never opens, so such an
    # expression's parameters and locals never fold into extra_locals for its
    # subtree and read as by-name references (#2241 family). A top-level
    # `const f = function (…) {}` is tracked via its declarator and was already
    # fine; the inline/nested forms are what this covers.
    function_boundary_types=frozenset({"function_declaration", "generator_function_declaration", "arrow_function", "method_definition", "function_expression", "generator_function"}),
    import_handler=_import_js,
)

_TS_CONFIG = LanguageConfig(
    ts_module="tree_sitter_typescript",
    ts_language_fn="language_typescript",
    class_types=frozenset({
        "class_declaration",
        "abstract_class_declaration",  # TS abstract class
        "interface_declaration",   # parity with Java/C#
        "enum_declaration",        # named enums
        "type_alias_declaration",  # named type aliases
    }),
    # `abstract_method_signature`: an abstract class's method is a contract
    # declaration exactly like an `interface`'s `method_signature` (already
    # captured) — a subclass must implement it. Without it the abstract method
    # was dropped, so the base of an `abstract class` sat in the graph with only
    # its concrete methods and no node for the overridden contract.
    function_types=frozenset({"function_declaration", "generator_function_declaration", "method_definition", "method_signature", "abstract_method_signature"}),
    import_types=frozenset({"import_statement", "export_statement"}),
    call_types=frozenset({"call_expression", "new_expression"}),
    call_function_field="function",
    call_accessor_node_types=frozenset({"member_expression"}),
    call_accessor_field="property",
    call_accessor_object_field="object",
    # `function_expression`: see the note on the JS config above.
    function_boundary_types=frozenset({"function_declaration", "generator_function_declaration", "arrow_function", "method_definition", "function_expression", "generator_function"}),
    import_handler=_import_js,
)

# .tsx files must use the TSX grammar (JSX-aware), not the plain TypeScript grammar.
# tree-sitter-typescript ships two languages: language_typescript (for .ts) and
# language_tsx (for .tsx). Parsing .tsx with language_typescript silently fails on
# JSX expressions, dropping any call_expression nested inside JSX (e.g. {fmtDate(x)}).
_TSX_CONFIG = LanguageConfig(
    ts_module="tree_sitter_typescript",
    ts_language_fn="language_tsx",
    class_types=_TS_CONFIG.class_types,
    function_types=_TS_CONFIG.function_types,
    import_types=_TS_CONFIG.import_types,
    # JSX component usage (`<Comp />`) renders Comp; extracted like a call.
    call_types=_TS_CONFIG.call_types | {"jsx_opening_element", "jsx_self_closing_element"},
    call_function_field=_TS_CONFIG.call_function_field,
    call_accessor_node_types=_TS_CONFIG.call_accessor_node_types,
    call_accessor_field=_TS_CONFIG.call_accessor_field,
    call_accessor_object_field=_TS_CONFIG.call_accessor_object_field,
    function_boundary_types=_TS_CONFIG.function_boundary_types,
    import_handler=_TS_CONFIG.import_handler,
)

_RATIONALE_PREFIXES = ("# NOTE:", "# IMPORTANT:", "# HACK:", "# WHY:", "# RATIONALE:", "# TODO:", "# FIXME:")


def _shorten_rationale_label(text: str, width: int = 80) -> str:
    """Collapse whitespace and truncate ``text`` to ``width`` chars for a
    rationale node label, cutting on a word boundary rather than mid-word.
    Shared by the Python and JS/TS rationale extractors (#2206).

    ``textwrap.shorten`` collapses to just the placeholder when the first
    "word" alone exceeds ``width`` (e.g. a docstring/comment that opens with
    an unbroken URL) -- that would emit a content-free label, so fall back to
    a plain character truncation of the normalized text in that case.
    """
    # Redact BEFORE shortening: truncating first could cut a token mid-way and
    # leave an unredactable prefix in the label.
    text = redact_secrets(text)
    label = textwrap.shorten(text, width=width, placeholder="…")
    if label in ("", "…"):
        flat = " ".join(text.split())
        label = flat if len(flat) <= width else flat[: width - 1] + "…"
    return label


def _is_autogenerated_python(source: bytes) -> bool:
    """Return True if this Python file is auto-generated and its module docstring is noise.

    Covers: Alembic/Flask-Migrate revisions, Django migrations, protobuf/gRPC/OpenAPI stubs.
    Module docstrings in these files are change annotations or boilerplate, not rationale.
    """
    head = source[:2048].decode("utf-8", errors="replace")
    # Generic generated-file markers (protobuf, gRPC, OpenAPI codegen, etc.)
    if any(m in head for m in ("DO NOT EDIT", "@generated", "Generated by the protocol buffer")):
        return True
    # Alembic / Flask-Migrate revision files
    if (re.search(r"^revision\s*[:=]", head, re.MULTILINE)
            and "def upgrade(" in head
            and "down_revision" in head):
        return True
    # Django migrations
    if "class Migration(migrations.Migration)" in head and "operations" in head:
        return True
    return False


def _extract_python_rationale(path: Path, result: dict) -> None:
    """Post-pass: extract docstrings and rationale comments from Python source.
    Mutates result in-place by appending to result['nodes'] and result['edges'].
    """
    try:
        import tree_sitter_python as tspython
        from tree_sitter import Language, Parser
        language = Language(tspython.language())
        parser = Parser(language)
        source = _read_source_bytes(path, warn=False)
        tree = parser.parse(source)
        root = tree.root_node
    except Exception:
        return

    # Extract dynamic sys.path modifications (#5253): sys.path.insert / sys.path.append
    sys_path_entries: list[str] = []
    for stmt in root.children:
        if stmt.type != "expression_statement":
            continue
        for child in stmt.children:
            if child.type == "call":
                fn = child.child_by_field_name("function")
                if fn and fn.type == "attribute":
                    attr = fn.child_by_field_name("attribute")
                    obj = fn.child_by_field_name("object")
                    if attr and obj and obj.type == "attribute":
                        sub_attr = obj.child_by_field_name("attribute")
                        sub_obj = obj.child_by_field_name("object")
                        if (
                            source[sub_obj.start_byte:sub_obj.end_byte] == b"sys"
                            and source[sub_attr.start_byte:sub_attr.end_byte] == b"path"
                            and source[attr.start_byte:attr.end_byte] in (b"insert", b"append")
                        ):
                            args = child.child_by_field_name("arguments")
                            if args:
                                for a in args.children:
                                    if a.type in ("string", "concatenated_string"):
                                        val = source[a.start_byte:a.end_byte].decode("utf-8", errors="replace")
                                        val = val.strip("\"'")
                                        if val:
                                            sys_path_entries.append(val)
    if sys_path_entries:
        result["_python_sys_path_entries"] = sys_path_entries

    stem = _file_stem(path)
    str_path = str(path)
    nodes = result["nodes"]
    edges = result["edges"]
    seen_ids = {n["id"] for n in nodes}
    file_nid = _make_id(str(path))

    def _get_docstring(body_node) -> tuple[str, int] | None:
        """A docstring is the first STATEMENT in a module/class/function body.

        A leading `comment` node — the shebang line essentially every
        executable script starts with, a coding-declaration or license
        header, or any ordinary comment — is not a statement: tree-sitter
        still parses it as a sibling child of the body, but Python's own
        docstring rule skips right over it. The old unconditional `break`
        after the first loop iteration stopped at that comment instead of
        looking past it, so a module docstring behind a shebang (or any
        leading comment) was silently never found (#3312).
        """
        if not body_node:
            return None
        for child in body_node.children:
            if child.type == "comment":
                continue
            if child.type == "expression_statement":
                for sub in child.children:
                    if sub.type in ("string", "concatenated_string"):
                        text = source[sub.start_byte:sub.end_byte].decode("utf-8", errors="replace")
                        text = text.strip("\"'").strip('"""').strip("'''").strip()
                        if len(text) > 20:
                            return text, child.start_point[0] + 1
            break
        return None

    def _add_rationale(text: str, line: int, parent_nid: str) -> None:
        # Normalize whitespace before truncating, not after: slicing raw text
        # first can land mid-word, leave a run of literal spaces where a
        # newline + indentation used to be, or end on a "." that turns into
        # an Obsidian "..md" filename once export.py appends the extension.
        label = _shorten_rationale_label(text)
        rid = _make_id(stem, "rationale", str(line))
        if rid not in seen_ids:
            seen_ids.add(rid)
            nodes.append({
                "id": rid,
                "label": label,
                "file_type": "rationale",
                "source_file": str_path,
                "source_location": f"L{line}",
            })
        edges.append({
            "source": rid,
            "target": parent_nid,
            "relation": "rationale_for",
            "confidence": "EXTRACTED",
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": 1.0,
        })

    # Module-level docstring — skip for auto-generated files (Alembic, Django
    # migrations, protobuf stubs, etc.) whose module docstrings are revision
    # annotations, not architectural rationale.
    if not _is_autogenerated_python(source):
        ds = _get_docstring(root)
        if ds:
            _add_rationale(ds[0], ds[1], file_nid)

    # Class and function docstrings
    def walk_docstrings(node, parent_nid: str) -> None:
        t = node.type
        if t == "class_definition":
            name_node = node.child_by_field_name("name")
            body = node.child_by_field_name("body")
            if name_node and body:
                class_name = source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace")
                nid = _make_id(parent_nid, class_name) if parent_nid != file_nid else _make_id(stem, class_name)
                ds = _get_docstring(body)
                if ds:
                    _add_rationale(ds[0], ds[1], nid)
                for child in body.children:
                    walk_docstrings(child, nid)
            return
        if t == "function_definition":
            name_node = node.child_by_field_name("name")
            body = node.child_by_field_name("body")
            if name_node and body:
                func_name = source[name_node.start_byte:name_node.end_byte].decode("utf-8", errors="replace")
                nid = _make_id(parent_nid, func_name) if parent_nid != file_nid else _make_id(stem, func_name)
                ds = _get_docstring(body)
                if ds:
                    _add_rationale(ds[0], ds[1], nid)
            return
        for child in node.children:
            walk_docstrings(child, parent_nid)

    walk_docstrings(root, file_nid)

    # Rationale comments (# NOTE:, # IMPORTANT:, etc.)
    source_text = source.decode("utf-8", errors="replace")
    for lineno, line_text in enumerate(source_text.splitlines(), start=1):
        stripped = line_text.strip()
        if any(stripped.startswith(p) for p in _RATIONALE_PREFIXES):
            _add_rationale(stripped, lineno, file_nid)


_TS_IMPORT_CALL_RE = re.compile(
    rb"\bimport\s*\(\s*['\"][^'\"\r\n]+['\"]\s*\)"
)


def _ts_import_is_code(root: Any, start: int) -> bool:
    """Return whether an import-call match starts in executable source.

    Regex matching is only used to locate a literal specifier; comments,
    strings, regular expressions, and template text must never be fed into the
    structural masking pass.  A template substitution is executable again, so
    it is the one exception to the ``template_string`` guard.
    """
    node = root.descendant_for_byte_range(start, start + 1)
    if node is None:
        # A malformed tree can leave a byte range uncovered. Treat it as code
        # and let the structural pass decide whether it belongs to a type list;
        # never turn an uncertain lexical result into a crash.
        return True
    in_template_substitution = False
    while node is not None:
        if node.type == "comment" or node.type in ("string", "regex", "regex_pattern"):
            return False
        if node.type == "template_substitution":
            in_template_substitution = True
        elif node.type == "template_string" and not in_template_substitution:
            return False
        node = node.parent
    return True


def _ts_type_argument_ranges(root: Any, *, call_only: bool) -> list[tuple[int, int]]:
    """Collect byte ranges tree-sitter already parsed as type arguments."""
    ranges: list[tuple[int, int]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "type_arguments":
            parent = node.parent
            if not call_only or (
                parent is not None and parent.type in ("call_expression", "new_expression")
            ):
                ranges.append((node.start_byte, node.end_byte))
        stack.extend(node.children)
    return ranges


# Sorted type-argument ranges prepared for lookup: (starts, spans, prefix_max_end).
# See _ts_build_range_index. A real alias, not a string: quoting the right-hand
# side would make this a `str` value, which type checkers reject as a type.
_TsRangeIndex = tuple[list[int], list[tuple[int, int]], list[int]]


def _ts_ranges_containing(
    ranges: _TsRangeIndex, offset: int
) -> list[tuple[int, int]]:
    """Return the ranges in ``ranges`` that contain ``offset``.

    Scanning the full range list for every match made
    :func:`_normalize_ts_import_types` O(matches x ranges); on a large monorepo
    file with thousands of generic calls and thousands of ``import(...)`` types
    that quadratic blowup pinned a worker at 100% CPU with no output and no file
    I/O, so extraction never finished (#3359).

    Every range containing ``offset`` must start at or before it, so binary-search
    to the last such start and walk left. A range that ends before ``offset`` is
    not itself a hit but must not stop the walk -- a closed sibling can sit inside
    an enclosing range that does contain ``offset``. The index's running maximum of
    ends (``prefix_max_end``) gives the correct stop: once no range at or before
    this position reaches past ``offset``, none of the remaining ones can.
    """
    starts, spans, prefix_max_end = ranges
    hits: list[tuple[int, int]] = []
    index = bisect_right(starts, offset) - 1
    while index >= 0 and prefix_max_end[index] > offset:
        start, end = spans[index]
        if end > offset:
            hits.append((start, end))
        index -= 1
    hits.reverse()
    return hits


def _ts_build_range_index(root: Any, *, call_only: bool) -> _TsRangeIndex:
    """Index :func:`_ts_type_argument_ranges` for :func:`_ts_ranges_containing`.

    Returns the ranges sorted by start, split into a bare ``starts`` list for
    :func:`bisect_right`, plus a prefix-maximum of ``end`` values so a lookup can
    tell when no earlier range can still reach a given offset.
    """
    spans = sorted(_ts_type_argument_ranges(root, call_only=call_only))
    starts = [start for start, _ in spans]
    prefix_max_end: list[int] = []
    running = -1
    for _, end in spans:
        running = max(running, end)
        prefix_max_end.append(running)
    return starts, spans, prefix_max_end


def _ts_error_nodes(root: Any) -> list[Any]:
    """Return parser error nodes without depending on a grammar's error name."""
    errors: list[Any] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_error:
            errors.append(node)
        stack.extend(node.children)
    return errors


def _ts_mask_candidate_is_malformed(
    original_root: Any,
    masked_range: tuple[int, int],
    errors: list[Any],
) -> bool:
    """Tell whether a masked generic is backed by an actual parse failure.

    A valid runtime comparison can have the same token shape as a generic call
    after the import is replaced (``a < import("x") > (a)``).  Tree-sitter
    exposes the opening ``<`` as a binary operator in the original tree for
    both forms, so the structural second pass alone cannot distinguish them.
    Only repair that ambiguity when the original parser has an error adjacent
    to the candidate's closing angle; that is the signature of the known
    ``import(...)``-type grammar failure.  Valid comparisons, including ones
    nested in another call's arguments, remain byte-for-byte untouched.
    """
    start, end = masked_range
    opener = original_root.descendant_for_byte_range(start, start + 1)
    if opener is None or opener.type != "<":
        # A grammar that already gives us a structural type_arguments node is
        # safe to normalize; no binary/comparison ambiguity is present.
        return True
    if opener.parent is None or opener.parent.type != "binary_expression":
        return True

    # A malformed generic's ERROR starts at the closing `>` (or at the call
    # punctuation immediately following it). Keep this window deliberately
    # narrow so an unrelated syntax error elsewhere cannot authorize masking a
    # valid runtime comparison.
    for error in errors:
        if error.start_byte <= end + 2 and error.end_byte >= end - 1:
            return True
    return False


_TS_EXPORT_TYPE_STAR_RE = re.compile(rb"\bexport\s+(type)\s*\*")


def _normalize_ts_export_type_star(source: bytes) -> bytes | None:
    """Rewrite ``export type * from "..."`` to a plain ``export * from "..."``.

    TS 5.0's type-only star re-export has no equivalent in tree-sitter-typescript
    0.23 (the latest release as of #3942): the grammar raises an ERROR on the
    ``type`` keyword in this position and the whole file is dropped, losing
    every symbol, not just the one statement. The construct is erased at
    compile time, the same as ``import type`` / ``export type { X }``, so the
    graph only needs the re-export edge, not the type-only distinction —
    blank out ``type`` (keeping every other byte and offset identical) so the
    grammar parses the ordinary, already-supported ``export * from "..."``
    form instead. Unlike ``import(...)``, this prefix is never ambiguous with
    a runtime expression, so no AST-based disambiguation pass is needed here.
    """
    matches = list(_TS_EXPORT_TYPE_STAR_RE.finditer(source))
    if not matches:
        return None
    masked = bytearray(source)
    for match in matches:
        start, end = match.span(1)
        masked[start:end] = b" " * (end - start)
    return bytes(masked)


def _normalize_ts_import_types(source: bytes, *, tsx: bool = False) -> bytes | None:
    """Rewrite only syntactic TypeScript ``import(...)`` type arguments.

    The first implementation of #3154 used a ``<...>`` regular expression.
    In semicolon-less code that expression could span two comparison
    operators, so a *runtime* dynamic import was blanked before parsing.  A
    temporary, byte-preserving mask lets tree-sitter identify the actual
    ``type_arguments`` node without asking it to parse the known-invalid
    ``import(...)`` call-site form.  We then rewrite only placeholders inside
    call/new-expression type arguments.  Keeping every replacement the same
    byte length preserves source offsets and line locations.
    """
    raw_matches = list(_TS_IMPORT_CALL_RE.finditer(source))
    if not raw_matches:
        return None

    # tree-sitter is already a required TypeScript dependency for extraction.
    # If it cannot be loaded here, leave the source untouched; the normal AST
    # path will report its own dependency/parser error rather than applying an
    # unsafe textual guess.
    try:
        import tree_sitter_typescript as ts_typescript
        from tree_sitter import Language, Parser

        language_factory = (
            ts_typescript.language_tsx if tsx else ts_typescript.language_typescript
        )
        parser = Parser(Language(language_factory()))
        original_root = parser.parse(source).root_node
    except Exception:
        return None

    matches = [
        match for match in raw_matches
        if _ts_import_is_code(original_root, match.start())
    ]
    if not matches:
        return None

    # If the original tree already has a type_arguments node around a match,
    # its syntax is parseable as written. This includes the grammar's deliberate
    # comparison-vs-generic ambiguity (`a < b, import("...") > (d)`); retaining
    # that source is essential because it is a runtime expression, not a type.
    original_type_ranges = _ts_build_range_index(original_root, call_only=False)
    matches = [
        match for match in matches
        if not _ts_ranges_containing(original_type_ranges, match.start())
    ]
    if not matches:
        return None

    def placeholder(match: "re.Match[bytes]") -> bytes:
        # Keep CR/LF bytes intact. The first byte becomes an ordinary type
        # identifier and the remaining bytes are padding, so every downstream
        # byte offset remains identical to the user's source.
        matched = match.group(0)
        return b"T" + re.sub(rb"[^\r\n]", b" ", matched[1:])

    masked = bytearray(source)
    for match in matches:
        masked[match.start():match.end()] = placeholder(match)

    root = parser.parse(bytes(masked)).root_node

    # Only call/new-expression type arguments need this workaround. Ordinary
    # type annotations already parse ``import(...)`` correctly and should keep
    # their native AST shape. A range from an outer call's type_arguments also
    # covers nested generic arguments.
    type_argument_ranges = _ts_build_range_index(root, call_only=True)
    errors = _ts_error_nodes(original_root)

    # `type_argument_ranges` is an index tuple, so test the spans it holds --
    # the tuple itself is always truthy.
    if not type_argument_ranges[1]:
        return None

    norm = bytearray(source)
    changed = False
    for match in matches:
        containing_ranges = _ts_ranges_containing(type_argument_ranges, match.start())
        if containing_ranges and any(
            _ts_mask_candidate_is_malformed(original_root, candidate, errors)
            for candidate in containing_ranges
        ):
            norm[match.start():match.end()] = placeholder(match)
            changed = True
    return bytes(norm) if changed else None


def extract_python(path: Path, *, root: Path | None = None) -> dict:
    """Extract classes, functions, and imports from a .py file via tree-sitter AST."""
    result = _extract_generic(path, _PYTHON_CONFIG, scan_root=root)
    if "error" not in result:
        _extract_python_rationale(path, result)
    return result


_TS_TYPED_TAG_RE = re.compile(
    rb"(?<![A-Za-z0-9_$])(?P<tag>[A-Za-z_$][A-Za-z0-9_$]*)"
    rb"(?P<types><\s*\{[^{}]*\}\s*\[\s*\]\s*>)(?=\s*`)"
)

_TS_QUALIFIED_IMPORT_TYPE_RE = re.compile(
    rb"\bimport\s*\(\s*['\"][^'\"\r\n]+['\"]\s*\)\s*\."
    rb"(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)(?=\s*<)"
)


def _normalize_ts_tag_and_import_annotations(source: bytes, *, tsx: bool = False) -> bytes | None:
    """Repair two parser gaps without changing runtime expressions or byte offsets.

    A typed tagged template with an object-array type and an import-qualified
    generic type annotation are valid TypeScript, but this grammar can lose
    later declarations. Mask only confirmed type syntax in a temporary parse;
    the original source and line/byte positions remain untouched.
    """
    tags = list(_TS_TYPED_TAG_RE.finditer(source))
    imports = list(_TS_QUALIFIED_IMPORT_TYPE_RE.finditer(source))
    if not tags and not imports:
        return None
    try:
        import tree_sitter_typescript as ts_typescript
        from tree_sitter import Language, Parser
        factory = ts_typescript.language_tsx if tsx else ts_typescript.language_typescript
        parser = Parser(Language(factory()))
        original = parser.parse(source).root_node
    except Exception:
        return None
    if not original.has_error:
        return None

    # A missing token at the tagged template's backtick distinguishes the
    # grammar failure from a correctly parsed expression elsewhere in the file.
    missing = []
    stack = [original]
    while stack:
        node = stack.pop()
        if node.is_missing:
            missing.append(node.start_byte)
        stack.extend(node.children)

    candidates = []
    for match in tags:
        start, end = match.span('types')
        backtick = source.find(b'`', end)
        if (backtick >= 0 and any(end <= pos <= backtick for pos in missing)
                and _ts_import_is_code(original, match.start('tag'))):
            candidates.append((start, end, match.start('tag'), 'tag'))
    for match in imports:
        if _ts_import_is_code(original, match.start()):
            candidates.append((match.start(), match.start('name'), match.start('name'), 'annotation'))
    if not candidates:
        return None

    masked = bytearray(source)
    for start, end, _, _ in candidates:
        masked[start:end] = re.sub(rb'[^\r\n]', b' ', source[start:end])
    recovered = parser.parse(bytes(masked)).root_node
    accepted = []
    for start, end, anchor, kind in candidates:
        node = recovered.descendant_for_byte_range(anchor, anchor + 1)
        while node is not None:
            if kind == 'annotation' and node.type == 'type_annotation':
                accepted.append((start, end))
                break
            if kind == 'tag' and node.type == 'call_expression':
                arguments = node.child_by_field_name('arguments')
                if arguments is not None and arguments.type == 'template_string':
                    accepted.append((start, end))
                break
            node = node.parent
    if not accepted:
        return None
    result = bytearray(source)
    for start, end in accepted:
        result[start:end] = masked[start:end]
    return bytes(result)


def extract_js(path: Path) -> dict:
    """Extract classes, functions, arrow functions, and imports from a .js/.ts/.tsx/.mts/.cts file."""
    suffix = effective_suffix(path).lower()
    is_ts = suffix in (".ts", ".tsx", ".mts", ".cts")
    if suffix == ".tsx":
        config = _TSX_CONFIG
    elif suffix in (".ts", ".mts", ".cts"):
        config = _TS_CONFIG
    else:
        config = _JS_CONFIG
    source_override = None
    type_only_import_offsets: set[int] = set()
    if is_ts:
        try:
            source = _read_source_bytes(path)
            working = _normalize_ts_export_type_star(source) or source
            normalized = _normalize_ts_import_types(working, tsx=suffix == ".tsx")
            if normalized is not None:
                type_only_import_offsets.update(
                    match.start() for match in _TS_IMPORT_CALL_RE.finditer(working)
                    if normalized[match.start():match.start() + 6] != b'import'
                )
            working = normalized if normalized is not None else working
            before_annotations = working
            normalized = _normalize_ts_tag_and_import_annotations(
                before_annotations, tsx=suffix == ".tsx"
            )
            if normalized is not None:
                type_only_import_offsets.update(
                    match.start() for match in _TS_QUALIFIED_IMPORT_TYPE_RE.finditer(before_annotations)
                    if normalized[match.start():match.start() + 6] != b'import'
                )
            working = normalized if normalized is not None else working
            source_override = working if working is not source else None
        except OSError:
            pass
    result = _extract_generic(path, config, source_override=source_override)
    if "error" not in result:
        _extract_js_rationale(path, result)
        _rescue_js_dynamic_imports(path, result, type_only_import_offsets=type_only_import_offsets)
    return result


def _rescue_js_dynamic_imports(
    path: Path, result: dict, *, type_only_import_offsets: set[int] | None = None
) -> None:
    """Recover ``import('…')`` edges the AST pass does not emit for plain JS/TS.

    tree-sitter models ``await import('x')`` as a ``call_expression``, not an
    ``import_statement``, so the specifier only reaches the graph when
    ``walk_calls`` visits that call — which it never does at module scope
    (only function bodies are walked for calls). The Svelte/Astro/Vue
    extractors already patch the same gap by regex because their AST pass
    fails wholesale; plain ``.ts``/``.js`` was left out on the reasoning that
    its AST pass "works". It works for STATIC imports; dynamic ones outside a
    walked body fell through silently (#2575), and because they cluster under
    hub modules the loss compounds with ``affected`` traversal depth.

    Dedupe: a dynamic import the AST pass DID capture is already in the graph
    as an ``imports_from`` edge marked ``deferred`` (``_dynamic_import_js``).
    Re-emitting it here as a second ``dynamic_import`` edge would state the
    same fact twice, so a match whose resolved target already has a deferred
    edge FROM THIS FILE'S NODE is skipped. The source check matters: the AST
    pass anchors the edge on the enclosing function when the ``import()`` is
    written inside one, and that is a different fact from "this file depends on
    that module" — the only one file-level traversal can use (#2584).

    Regex false positives in comments/strings are the precedented trade of
    the Svelte/Vue rescues; a ``//``-prefix guard covers the common case.
    """
    try:
        import re as _re
        src = _read_source_text(path, warn=False)
        if not _re.search(r"(?<!\w)import\s*\(", src):  # cheap bail — most files have none
            return
        type_only_positions: set[int] = set()
        if effective_suffix(path).lower() in (".ts", ".tsx", ".mts", ".cts"):
            from tree_sitter import Language, Parser
            import tree_sitter_typescript as ts_typescript

            raw_source = _read_source_bytes(path, warn=False)
            factory = (ts_typescript.language_tsx if effective_suffix(path).lower() == ".tsx"
                       else ts_typescript.language_typescript)
            root = Parser(Language(factory())).parse(raw_source).root_node
            type_only_import_offsets = set(type_only_import_offsets or ())
            type_only_import_offsets.update(
                match.start() for match in _TS_IMPORT_CALL_RE.finditer(raw_source)
                if _js_import_is_type_only(
                    root.descendant_for_byte_range(match.start(), match.start() + 1)
                )
            )
        if type_only_import_offsets:
            # The AST uses UTF-8 bytes with original line endings, whereas the
            # rescue pass reads text with universal-newline translation. Map
            # offsets in one pass so CRLF, BOM and non-ASCII text stay aligned.
            raw_source = _read_source_bytes(path, warn=False)
            cursor = position = 0
            for offset in sorted(type_only_import_offsets):
                if offset < cursor or raw_source[offset:offset + 6] != b'import':
                    continue
                segment = raw_source[cursor:offset].decode('utf-8')
                position += len(segment.replace('\r\n', '\n').replace('\r', '\n'))
                type_only_positions.add(position)
                cursor = offset
        existing_ids = {n["id"] for n in result.get("nodes", [])}
        file_node_id = _make_id(str(path))
        aliases = _load_tsconfig_aliases(path.parent)
        base_url = _load_tsconfig_base_url(path.parent)
        deferred_ids: set[str] = set()
        deferred_files: set[str] = set()
        rescued_targets: set[str] = set()
        for e in result.get("edges", []):
            # Only a FILE-level deferred edge makes the rescue redundant (#2584).
            #
            # `_dynamic_import_js` emits `caller_nid -> target`, and `caller_nid` is this
            # file's node only when the `import()` sits at module scope. Written inside a
            # function it is that function's node — a different fact, at a granularity
            # `affected` does not walk. Matching on target alone treated the two as one and
            # skipped the rescue, so a dynamic import inside a function ended up with no
            # file-level edge at all. The reverse walk then reached the enclosing function
            # and stopped: the only edge pointing at it is `contains`, deliberately kept out
            # of DEFAULT_AFFECTED_RELATIONS.
            #
            # Measured on a ~700-file TS repo: `affected --depth 3` returned 39 of 49 truly
            # affected files (recall 0.80, precision 1.00) and deeper traversal did not help,
            # which is a dead end rather than a depth limit. It stayed hidden because the
            # usual case still resolves — when the next importer imports that exact symbol
            # by name there IS an edge into the function. Switch that importer to
            # `import * as ns` or a side-effect `import './dyn'` and the same graph goes
            # silent.
            if (e.get("deferred") and e.get("relation") == "imports_from"
                    and e.get("source") == file_node_id):
                deferred_ids.add(e.get("target"))
                tf = e.get("target_file")
                if tf:
                    try:
                        deferred_files.add(str(Path(tf).resolve()))
                    except OSError:
                        deferred_files.add(str(tf))
        # `(?<!\w)` so `fooimport('x')` and `_import('x')` do not match. The
        # backtick alternative mirrors _dynamic_import_js's template-string
        # handling: a literal `import(`./x`)` resolves, `${`-substituted ones
        # are excluded (no `$` in the class) as statically unresolvable.
        for m in _re.finditer(
            r"""(?<!\w)import\s*\(\s*(?:'([^'\n]+)'|"([^"\n]+)"|`([^`$\n]+)`)\s*\)""",
            src,
        ):
            # TypeScript import types are not executable import() calls.
            # Regex offsets are characters, while tree-sitter offsets are bytes.
            if m.start() in type_only_positions:
                continue
            raw = m.group(1) or m.group(2) or m.group(3)
            if not raw:
                continue
            line_start = src.rfind("\n", 0, m.start()) + 1
            if "//" in src[line_start:m.start()]:
                continue  # line-commented-out import
            resolution = _resolve_rescued_specifier(path, raw, aliases, base_url)
            if resolution is None:
                continue
            node_id, _stub_sf, resolved_file, _is_external = resolution
            # AST-captured already: same resolved target id, same resolved
            # on-disk file, or the engine's ref-namespaced external id.
            if node_id in deferred_ids or _make_id("ref", raw) in deferred_ids:
                continue
            if resolved_file is not None:
                try:
                    if str(resolved_file.resolve()) in deferred_files:
                        continue
                except OSError:
                    pass
            # One file depending on one module is one file-level fact, however many
            # call sites defer it. Pre-existing (two module-scope `import('./x')` in one
            # file already emitted two identical edges on v8), but #2584 routes every
            # in-function dynamic import through here too, which would turn an edge case
            # into the common one — a hub module deferred from eight functions of the same
            # file would carry eight identical arrows.
            emit_key = str(resolved_file.resolve()) if resolved_file is not None else raw
            if emit_key in rescued_targets:
                continue
            rescued_targets.add(emit_key)
            _emit_rescued_import(
                result, existing_ids, file_node_id, path, raw,
                "dynamic_import", aliases, base_url,
            )
    except Exception:
        pass


_JS_RATIONALE_PREFIXES = (
    "// NOTE:", "// IMPORTANT:", "// HACK:", "// WHY:", "// RATIONALE:",
    "// TODO:", "// FIXME:",
    "* NOTE:", "* IMPORTANT:", "* HACK:", "* WHY:", "* RATIONALE:",
    "* TODO:", "* FIXME:",
)

# Doc-reference tokens worth first-classing as graph nodes. Deliberately
# conservative: ADR-NNNN (Architecture Decision Records, any zero padding)
# and RFC NNNN / RFC-NNNN.
_JS_DOC_REF_RE = re.compile(r"\b(ADR[- ]?\d{1,5}|RFC[- ]?\d{1,5})\b", re.IGNORECASE)

# Only look for doc references inside comments, not string literals or code.
_JS_COMMENT_LINE_RE = re.compile(r"^\s*(//|/\*|\*)")


def _extract_js_rationale(path: Path, result: dict) -> None:
    """Post-pass: extract rationale comments and doc references from JS/TS source.
    Mutates result in-place by appending to result['nodes'] and result['edges'].
    """
    try:
        source_text = _read_source_text(path, warn=False)
    except Exception:
        return

    stem = _file_stem(path)
    str_path = str(path)
    nodes = result["nodes"]
    edges = result["edges"]
    seen_ids = {n["id"] for n in nodes}
    file_nid = _make_id(str(path))
    seen_doc_refs: set[str] = set()

    def _add_rationale(text: str, line: int) -> None:
        # Normalize whitespace before truncating, not after: slicing raw text
        # first can land mid-word, leave a run of literal spaces where a
        # newline + indentation used to be, or end on a "." that turns into
        # an Obsidian "..md" filename once export.py appends the extension.
        label = _shorten_rationale_label(text)
        rid = _make_id(stem, "rationale", str(line))
        if rid not in seen_ids:
            seen_ids.add(rid)
            nodes.append({
                "id": rid,
                "label": label,
                "file_type": "rationale",
                "source_file": str_path,
                "source_location": f"L{line}",
            })
        edges.append({
            "source": rid,
            "target": file_nid,
            "relation": "rationale_for",
            "confidence": "EXTRACTED",
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": 1.0,
        })

    def _add_doc_ref(token: str, line: int) -> None:
        # Normalize "adr 11" / "ADR-0011" spellings to a canonical "ADR-0011"
        # style label so references to the same document collapse to one node.
        kind, num = re.match(r"([A-Za-z]+)[- ]?(\d+)", token).groups()
        kind = kind.upper()
        label = f"{kind}-{num.zfill(4)}" if kind == "ADR" else f"{kind}-{num}"
        if label in seen_doc_refs:
            return
        seen_doc_refs.add(label)
        rid = _make_id("docref", label)
        if rid not in seen_ids:
            seen_ids.add(rid)
            nodes.append({
                "id": rid,
                "label": label,
                "file_type": "doc_ref",
                "source_file": str_path,
                "source_location": f"L{line}",
            })
        edges.append({
            "source": file_nid,
            "target": rid,
            "relation": "cites",
            "confidence": "EXTRACTED",
            "source_file": str_path,
            "source_location": f"L{line}",
            "weight": 1.0,
        })

    for lineno, line_text in enumerate(source_text.splitlines(), start=1):
        stripped = line_text.strip()
        if any(stripped.startswith(p) for p in _JS_RATIONALE_PREFIXES):
            _add_rationale(stripped.lstrip("/* "), lineno)
        if _JS_COMMENT_LINE_RE.match(line_text):
            for m in _JS_DOC_REF_RE.finditer(stripped):
                _add_doc_ref(m.group(1), lineno)


def _resolve_rescued_specifier(
    path: Path,
    raw: str,
    aliases,
    base_url,
) -> "tuple[str, str, Path | None, bool] | None":
    """Resolve a regex-rescued import specifier the way ``_import_js`` does.

    Returns ``(node_id, stub_source_file, resolved_file, is_external)`` — ``resolved_file``
    is the target as a real on-disk file, or None when the specifier is
    external or dangling. Returns None when no target can be minted at all
    (empty bare-import segment). Split out of :func:`_emit_rescued_import` so
    :func:`_rescue_js_dynamic_imports` can resolve a match FIRST and skip
    specifiers the AST pass already emitted, without duplicating the
    resolution rules.
    """
    if raw.startswith("."):
        resolved = _resolve_js_module_path(
            Path(os.path.normpath(path.parent / raw))
        )
        resolved_file = resolved if resolved is not None and resolved.is_file() else None
        return _make_id(str(resolved)), str(resolved), resolved_file, False
    # Check tsconfig.json path aliases (e.g. "$lib/" -> "src/lib/",
    # "@/" -> "src/") before treating as external. Mirrors _import_js
    # logic so alias imports resolve to the same file node IDs the
    # extractor creates (#701).
    resolved_alias = _resolve_tsconfig_alias(raw, aliases, base_url=base_url)
    if resolved_alias is not None:
        resolved_alias = _resolve_js_module_path(resolved_alias)
        resolved_file = (resolved_alias if resolved_alias is not None
                         and resolved_alias.is_file() else None)
        return _make_id(str(resolved_alias)), str(resolved_alias), resolved_file, False
    # Unmapped `@/` project-root convention fallback (#3357).
    if raw.startswith("@/"):
        resolved_unmapped = _resolve_js_module_path(raw, path.parent)
        if resolved_unmapped is not None and resolved_unmapped.is_file():
            return _make_id(str(resolved_unmapped)), str(resolved_unmapped), resolved_unmapped, False
    # Bare/scoped import (node_modules) - anchor to the PACKAGE, not the path
    # leaf: `lodash/fp/map` is a dependency on `lodash`, and `@a/utils` and
    # `@b/utils` are different packages that share a leaf.
    parts = raw.split("/")
    module_name = "/".join(parts[:2]) if raw.startswith("@") and len(parts) >= 2 else parts[0]
    if not module_name:
        return None
    return _make_id(module_name), module_name, None, True


def _emit_rescued_import(
    result: dict,
    existing_ids: set,
    file_node_id: str,
    path: Path,
    raw: str,
    relation: str,
    aliases,
    base_url,
) -> None:
    """Shared edge/stub emit for the Svelte/Astro/Vue regex-rescue import passes.

    Resolves the specifier the same way ``_import_js`` does — relative paths and
    tsconfig aliases both go through :func:`_resolve_js_module_path` so
    extensionless specifiers probe real on-disk extensions (``../lib/content``
    -> ``content.ts``) instead of a naive ``.js``->``.ts`` suffix swap.

    When the resolved target is a real file on disk, mirror ``_import_js``:
    emit ONLY the edge, stamped with ``target_file``, and mint no stub node.
    The #2169 canonicalization loop in :func:`extract` reads the stamp and
    repoints the edge at the real file node's canonical id. Minting a stub
    here would carry an absolute-path-derived id when the input path is
    absolute — a ghost node (e.g. ``private_tmp_..._src_lib_content``)
    duplicating the real ``src_lib_content`` node and clobbering its label on
    dedupe (#2195). Stub nodes are still minted for unresolved specifiers
    (externals, not-yet-created files) so prior behavior is preserved.
    """
    resolution = _resolve_rescued_specifier(path, raw, aliases, base_url)
    if resolution is None:
        return
    node_id, stub_source_file, resolved_file, is_external = resolution
    edge = {
        "source": file_node_id, "target": node_id,
        "relation": relation, "confidence": "EXTRACTED",
        "source_file": str(path),
    }
    if resolved_file is not None:
        # Real file on disk: edge only (no stub node), stamped so the #2169
        # canonicalization pass repoints it at the real node (#2195).
        edge["target_file"] = str(resolved_file)
        result.setdefault("edges", []).append(edge)
        return
    if node_id in existing_ids:
        # Edge target already a real node - just add the edge, don't add a node.
        result.setdefault("edges", []).append(edge)
        return
    stub: dict = {
        "id": node_id, "label": raw,
        "file_type": "code", "source_file": stub_source_file,
        "confidence": "EXTRACTED",
    }
    if is_external:
        # A bare/scoped specifier names a MODULE, not a path: the same package
        # imported from N files is one node, and it is the same package a
        # manifest in the corpus declares under that name. Mark it the way Swift
        # module anchors are marked (#1327) — `file_type=code` keeps build.py
        # validation happy, `type=module` exempts it from id-disambiguation — so
        # it collapses with that declaration instead of being salted apart from
        # it. Without this the salt renames the node and every importing edge is
        # left on the dead id, so a declared dependency silently loses all of its
        # inbound edges while an undeclared one keeps them (#3084).
        stub["type"] = "module"
        # For an external, `stub_source_file` is the package name (see
        # _resolve_rescued_specifier) — and the node IS that package, so name it
        # that way. `lodash/fp/map` and `lodash/debounce` are one `lodash` node,
        # and neither subpath should end up titling it.
        stub["label"] = stub_source_file
    result.setdefault("nodes", []).append(stub)
    result.setdefault("edges", []).append(edge)
    existing_ids.add(node_id)


# Languages whose identifiers are case-insensitive, so cross-file name resolution
# may fold case. Everywhere else, case is semantic (`Path` the class vs `PATH` the
# env var are distinct) and folding manufactures false edges / super-hubs (#1581).
_CASE_INSENSITIVE_EXTS = frozenset({
    ".php", ".phtml", ".php3", ".php4", ".php5", ".php7", ".phps",  # PHP fns/classes
    ".sql",                                                          # SQL identifiers
    ".nim", ".nims", ".nimble",                                      # Nim (style-insensitive)
    ".cbl", ".cob", ".cobol", ".cpy",
    ".vb",
})


def _lang_is_case_insensitive(source_file: object) -> bool:
    """True when the file's language resolves identifiers case-insensitively (#1581)."""
    if not source_file:
        return False
    return effective_suffix(str(source_file)).lower() in _CASE_INSENSITIVE_EXTS


# Language interop families for cross-file call resolution. A call in one language
# can never bind by name to a definition in another family — a TSX component does
# not invoke a Kotlin method, and a Python function does not invoke a Java one.
# Families are grouped by REAL interop so legitimate cross-language resolution
# keeps working: Kotlin/Java/Scala/Groovy share the JVM, C/C++/Objective-C/CUDA
# share headers and symbols (Swift bridges to Objective-C), and JS/TS variants
# (plus Vue/Svelte/Astro SFC script blocks) compile into one module graph.
# Extensions absent from this map (docs, configs, unknown languages) resolve to
# no family and are never filtered — same permissive default as before.
_LANG_FAMILY_BY_EXT: dict[str, str] = {
    # JS/TS module graph (SFCs embed JS/TS)
    ".js": "jsts", ".jsx": "jsts", ".mjs": "jsts", ".cjs": "jsts",
    ".ts": "jsts", ".tsx": "jsts", ".mts": "jsts", ".cts": "jsts",
    ".vue": "jsts", ".svelte": "jsts", ".astro": "jsts", ".ejs": "jsts",
    # JVM interop
    ".java": "jvm", ".kt": "jvm", ".kts": "jvm",
    ".scala": "jvm", ".groovy": "jvm", ".gradle": "jvm",
    # C-family: shared headers, Objective-C/C++ mix, Swift↔ObjC bridging
    ".c": "native", ".h": "native", ".cpp": "native", ".cc": "native",
    ".cxx": "native", ".hpp": "native", ".cu": "native", ".cuh": "native",
    ".metal": "native", ".m": "native", ".mm": "native", ".swift": "native",
    # Single-language families
    ".py": "python",
    ".go": "go",
    ".rs": "rust",
    ".cbl": "cobol", ".cob": "cobol", ".cobol": "cobol", ".cpy": "cobol",
    ".liquid": "liquid",
    ".r": "r",
    ".sol": "solidity",
    ".erl": "erlang", ".hrl": "erlang", ".escript": "erlang",
    ".rb": "ruby", ".rake": "ruby",
    ".php": "php", ".phtml": "php", ".php3": "php", ".php4": "php",
    ".php5": "php", ".php7": "php", ".phps": "php",
    ".cs": "dotnet", ".vb": "dotnet", ".razor": "dotnet", ".cshtml": "dotnet", ".xaml": "dotnet",
    ".lua": "lua", ".luau": "lua",
    ".zig": "zig",
    ".ex": "elixir", ".exs": "elixir",
    ".jl": "julia",
    ".dart": "dart",
    ".sql": "sql",
    ".sh": "shell", ".bash": "shell",
    ".ps1": "powershell", ".psm1": "powershell", ".psd1": "powershell",
}


def _lang_family(source_file: object) -> str | None:
    """Interop family of the file's language, or None when unknown/not code."""
    if not source_file:
        return None
    return _LANG_FAMILY_BY_EXT.get(effective_suffix(str(source_file)).lower())


# A language's own built-in throwable hierarchy, keyed by the interop family of
# the file that names it. `class FooApiException extends \Exception` in PHP means
# PHP's global `Exception`, so a same-named class defined in a file of ANOTHER
# family cannot be what it refers to (#2812). Scoped to built-in throwables on
# purpose: they are the names every language ships and every corpus subclasses,
# while a name a corpus commonly defines itself would suppress a real supertype
# edge. `_LANGUAGE_BUILTIN_GLOBALS` covers the adjacent call-target case and is
# deliberately separate — a flat set consulted at call sites, neither per-family
# nor consulted by supertype resolution.
_LANGUAGE_BUILTIN_BASE_CLASSES: dict[str, frozenset[str]] = {
    "php": frozenset({
        "Throwable", "Exception", "ErrorException", "Error", "TypeError",
        "ValueError", "ArgumentCountError", "ArithmeticError",
        "DivisionByZeroError", "RuntimeException", "LogicException",
        "InvalidArgumentException", "DomainException", "LengthException",
        "OutOfRangeException", "OutOfBoundsException", "RangeException",
        "OverflowException", "UnderflowException", "UnexpectedValueException",
        "BadFunctionCallException", "BadMethodCallException", "JsonException",
    }),
    "jvm": frozenset({
        "Throwable", "Exception", "RuntimeException", "Error",
        "IllegalArgumentException", "IllegalStateException",
        "UnsupportedOperationException", "IndexOutOfBoundsException",
        "NullPointerException", "IOException",
    }),
    "python": frozenset({
        "BaseException", "Exception", "ValueError", "TypeError", "KeyError",
        "IndexError", "RuntimeError", "NotImplementedError", "AttributeError",
        "OSError", "IOError", "StopIteration", "Warning", "UserWarning",
        "DeprecationWarning",
    }),
    "jsts": frozenset({
        "Error", "TypeError", "RangeError", "SyntaxError", "ReferenceError",
        "EvalError", "URIError", "AggregateError",
    }),
    "dotnet": frozenset({
        "Exception", "ApplicationException", "SystemException",
        "ArgumentException", "ArgumentNullException",
        "ArgumentOutOfRangeException", "InvalidOperationException",
        "NotImplementedException", "NotSupportedException",
    }),
    "ruby": frozenset({
        "Exception", "StandardError", "RuntimeError", "ArgumentError",
        "TypeError", "NameError", "NoMethodError", "IOError",
    }),
}

# Folded companion, for referrers whose language resolves identifiers
# case-insensitively (#1581) — PHP `extends \exception` names the same built-in
# as `extends \Exception`. Mirrors the `real_by_label` / `real_by_label_ci` pair.
_LANGUAGE_BUILTIN_BASE_CLASSES_CI: dict[str, frozenset[str]] = {
    family: frozenset(name.lower() for name in names)
    for family, names in _LANGUAGE_BUILTIN_BASE_CLASSES.items()
}


def _node_label_key(node: dict, fold: bool = False) -> str:
    label = str(node.get("label", "")).strip()
    # Keep underscores: they are significant identifier characters, so a private
    # `_Response` must not share a key with an external `Response` and absorb its
    # reference during stub rewiring (#4269). Only drop call/generic punctuation
    # (`()`, `<>`, `.`, whitespace) so `Foo()` and `Foo` still match.
    key = re.sub(r"[^a-zA-Z0-9_]+", "", label)
    return key.lower() if fold else key


def _is_top_level_function_definition(node: dict) -> bool:
    """A free/top-level function def (label ``name()``), not a method or type.

    Methods carry a leading dot (``.foo()``) or a qualifier (``Class.foo()``);
    excluding those keeps a bare-name reference from binding to a receiver-scoped
    method, which the receiver-typed resolvers own (#1781).
    """
    label = str(node.get("label", "")).strip()
    return (
        node.get("file_type") == "code"
        and label.endswith(")")
        and not label.startswith(".")
        and "." not in label
    )


def _rewire_unique_stub_nodes(
    nodes: list[dict], edges: list[dict], root: Path | None = None,
) -> None:
    """Map unresolved no-source stubs to a unique real definition with the same label."""
    scan_root = Path(root).resolve() if root is not None else None
    crate_by_dir: dict[Path, str | None] = {}

    def crate_of(source_file: str) -> str | None:
        """The crate a Rust file belongs to: its nearest Cargo.toml with a package
        name, looking no higher than the scan root. A file under none has no crate."""
        if not source_file:
            return None
        path = Path(source_file)
        if not path.is_absolute() and scan_root is not None:
            path = scan_root / path
        directory = path.parent
        walked: list[Path] = []
        crate: str | None = None
        while True:
            if directory in crate_by_dir:
                crate = crate_by_dir[directory]
                break
            walked.append(directory)
            manifest = directory / "Cargo.toml"
            if manifest.is_file() and (crate := package_name(manifest)):
                break
            if directory == scan_root or directory.parent == directory:
                break
            directory = directory.parent
        for seen in walked:  # every directory below a hit shares its crate
            crate_by_dir[seen] = crate
        return crate

    # The crates the corpus contains: a `use` naming one of these is an edge to
    # follow, anything else is a dependency outside the scan (#4699).
    workspace_crates: set[str] = set()
    for node in nodes:
        sf = str(node.get("source_file", ""))
        if sf.endswith(".rs") and (crate := crate_of(sf)):
            workspace_crates.add(crate)

    def _source_path(source_file: object) -> Path:
        path = Path(str(source_file or ""))
        if not path.is_absolute() and scan_root is not None:
            path = scan_root / path
        return path.resolve()

    def _module_file_for_name(source_file: object, module: str) -> bool:
        path = Path(str(source_file or ""))
        if path.name == "mod.rs":
            return path.parent.name == module
        return path.stem == module

    def _module_file_nodes(directory: Path, module: str) -> list[dict]:
        expected = {
            (directory / f"{module}.rs").resolve(),
            (directory / module / "mod.rs").resolve(),
        }
        return [
            node for node in nodes
            if str(node.get("source_file", "")).endswith(".rs")
            and _module_file_for_name(node.get("source_file"), module)
            and node.get("label") == Path(str(node.get("source_file", ""))).name
            and _source_path(node.get("source_file")) in expected
        ]

    declared_modules_by_file: dict[Path, set[str]] = {}

    def _declared_external_modules(source_path: Path) -> set[str]:
        source_path = source_path.resolve()
        if source_path in declared_modules_by_file:
            return declared_modules_by_file[source_path]
        try:
            import tree_sitter_rust as tsrust
            from tree_sitter import Language, Parser

            source = source_path.read_bytes()
            tree = Parser(Language(tsrust.language())).parse(source)
        except Exception:
            declared_modules_by_file[source_path] = set()
            return declared_modules_by_file[source_path]
        declared_modules_by_file[source_path] = {
            _read_text(name, source)
            for child in tree.root_node.named_children
            if child.type == "mod_item"
            and child.child_by_field_name("body") is None
            and (name := child.child_by_field_name("name")) is not None
        }
        return declared_modules_by_file[source_path]

    def _module_nodes_from(
        base: Path, modules: list[str], parent_file: Path | None,
    ) -> list[dict]:
        """Follow a full Rust module path through `name.rs`/`name/mod.rs` files."""
        if not modules:
            return [
                node for node in nodes
                if parent_file is not None
                and _source_path(node.get("source_file")) == parent_file.resolve()
                and node.get("label") == parent_file.name
            ]
        if parent_file is None:
            return []
        current_base = base
        found: list[dict] = []
        for index, module in enumerate(modules):
            if module not in _declared_external_modules(parent_file):
                return []
            found = _module_file_nodes(current_base, module)
            if len(found) != 1:
                return []
            if index < len(modules) - 1:
                parent_file = _source_path(found[0].get("source_file"))
                current_base = (
                    parent_file.parent if parent_file.name == "mod.rs"
                    else parent_file.parent / parent_file.stem
                )
        return found

    def _super_parent_file(origin: str, crate_lib: Path | None) -> Path | None:
        source = _source_path(origin)
        if crate_lib is None or source == crate_lib:
            return None
        if source.parent == crate_lib.parent:
            return crate_lib
        containing_module = source.parent.name
        parents = _module_file_nodes(source.parent.parent, containing_module)
        if len(parents) == 1:
            return _source_path(parents[0].get("source_file"))
        return None

    def _lib_file_for_crate(crate: str, origin: str) -> Path | None:
        libs = [
            _source_path(node.get("source_file"))
            for node in nodes
            if node.get("label") == "lib.rs"
            and str(node.get("source_file", "")).endswith(".rs")
            and crate_of(str(node.get("source_file", ""))) == crate
        ]
        if len(libs) == 1:
            return libs[0]
        own_path = _source_path(origin)
        return own_path if own_path.name == "lib.rs" and crate_of(origin) == crate else None

    def _unmanifested_module_nodes(
        origin: str, modules: list[str], root_name: str,
    ) -> list[dict]:
        """Resolve only modules declared along the containing lib.rs module path."""
        source = _source_path(origin)
        directory = source.parent
        lib_path: Path | None = None
        while True:
            candidate = directory / "lib.rs"
            if candidate.is_file():
                lib_path = candidate.resolve()
                break
            if scan_root is not None and directory.resolve() == scan_root:
                break
            parent = directory.parent
            if parent == directory:
                break
            directory = parent
        if lib_path is None:
            return []

        current_file = lib_path
        current_base = lib_path.parent
        if root_name == "super":
            current_file = _super_parent_file(origin, lib_path)
            if current_file is None:
                return []
            current_base = source.parent.parent if source.name == "mod.rs" else source.parent
        elif root_name == "self":
            current_file = source
            current_base = (
                source.parent if source.name in ("lib.rs", "main.rs", "mod.rs")
                else source.parent / source.stem
            )
        for index, module in enumerate(modules):
            if module not in _declared_external_modules(current_file):
                return []
            found = _module_file_nodes(current_base, module)
            if len(found) != 1:
                return []
            if index < len(modules) - 1:
                current_file = _source_path(found[0].get("source_file"))
                current_base = (
                    current_file.parent if current_file.name == "mod.rs"
                    else current_file.parent / current_file.stem
                )
        return found if modules else [
            node for node in nodes if _source_path(node.get("source_file")) == lib_path
        ]

    # A module import's final segment is not a Rust declaration label (the file
    # node is labelled `module.rs`), so symbol-name rewiring cannot reach it.
    # Resolve module-only paths for plain imports and grouped bindings through
    # the same declaration-aware file lookup.
    for edge in edges:
        info = edge.get("_rust_use_module_path")
        if not isinstance(info, dict):
            continue
        root_name = str(info.get("root", ""))
        segments = info.get("segments")
        if (
            not root_name or info.get("absolute")
            or not isinstance(segments, list)
            or not segments
            or not all(isinstance(item, str) for item in segments)
        ):
            continue
        origin = str(edge.get("source_file", ""))
        own = crate_of(origin) if origin.endswith(".rs") else None
        normalized_root = root_name.replace("-", "_")
        modules = list(segments[1:])
        local_root = False
        if root_name in ("crate", "self", "super"):
            if own is None:
                candidates = _unmanifested_module_nodes(origin, modules, root_name)
                if len(candidates) == 1 and isinstance(candidates[0].get("id"), str):
                    edge["target"] = candidates[0]["id"]
                continue
            target_crate = own
        elif own is not None and normalized_root == own:
            target_crate = own
        elif normalized_root in workspace_crates:
            target_crate = normalized_root
        elif own is None:
            candidates = _unmanifested_module_nodes(origin, modules, root_name)
            if len(candidates) == 1 and isinstance(candidates[0].get("id"), str):
                edge["target"] = candidates[0]["id"]
            continue
        elif root_name in _declared_external_modules(_source_path(origin)):
            # A leading segment declared beside this use is a local module path.
            target_crate = own
            modules = list(segments)
            local_root = True
        else:
            continue  # an external crate path must not bind to a local module

        if root_name == "super":
            source = _source_path(origin)
            crate_lib = _lib_file_for_crate(str(target_crate), origin)
            parent_file = _super_parent_file(origin, crate_lib)
            if parent_file is None:
                continue
            base = source.parent.parent if source.name == "mod.rs" else source.parent
        elif root_name == "self":
            source = _source_path(origin)
            parent_file = source
            base = (
                source.parent if source.name in ("lib.rs", "main.rs", "mod.rs")
                else source.parent / source.stem
            )
        elif local_root:
            source = _source_path(origin)
            parent_file = source
            base = (
                source.parent if source.name in ("lib.rs", "main.rs", "mod.rs")
                else source.parent / source.stem
            )
        else:
            lib_file = _lib_file_for_crate(str(target_crate), origin)
            if lib_file is None:
                continue
            parent_file = lib_file
            base = lib_file.parent
        candidates = _module_nodes_from(base, modules, parent_file)
        if len(candidates) == 1 and isinstance(candidates[0].get("id"), str):
            edge["target"] = candidates[0]["id"]

    # A crate can re-export another crate's item (`pub use core::Thing;`), so an
    # import that names the re-exporting crate reaches the defining one (#4699).
    # Keyed by (re-exporting crate, imported label) -> crates it re-exports from.
    reexports: dict[tuple[str, str], set[str]] = {}
    for edge in edges:
        info = edge.get("_rust_pub_use")
        owner = crate_of(str(edge.get("source_file", "")))
        if not isinstance(info, dict) or owner is None:
            continue
        root = str(info.get("root", ""))
        if root != "crate":
            reexports.setdefault((owner, str(info.get("label", ""))), set()).add(root)
    for _ in range(len(workspace_crates)):  # follow `pub use` chains across crates
        changed = False
        for (crate, label), targets in tuple(reexports.items()):
            more = {
                deep for root in tuple(targets)
                for deep in reexports.get((root, label), ())
            }
            if not more <= targets:
                targets |= more
                changed = True
        if not changed:
            break

    def in_stub_crate(stub: dict, candidates: list[dict]) -> list[dict]:
        """Keep the candidates that live in a crate the stub's `use` names.

        `_rust_use_roots` holds the first segment of every `use` binding the
        stub's name, with `crate` standing for this file's own crate. A stub
        with no Cargo.toml above it, or a candidate with none, keeps v8's
        label-only binding: without a manifest there is no crate to scope by.
        A crate the `use` names may re-export the item from another crate, so
        those crates count too — but only after the named crate itself, which
        always wins when it has the definition.
        """
        origin = str(stub.get("origin_file", ""))
        own = crate_of(origin) if origin.endswith(".rs") else None
        if own is None:
            return candidates
        roots = stub.get("_rust_use_roots") or ["crate"]
        label = str(stub.get("label", ""))
        named = {own if root == "crate" else root for root in roots} & workspace_crates
        allowed = set(named)
        for root in named:
            allowed |= reexports.get((root, label), set())

        def keep(crates: set[str]) -> list[dict]:
            return [
                candidate for candidate in candidates
                if not str(candidate.get("source_file", "")).endswith(".rs")
                or crate_of(str(candidate.get("source_file", ""))) in (crates | {None})
            ]

        scoped_named = keep(named)
        return scoped_named if len(scoped_named) == 1 else keep(allowed)

    real_by_label: dict[str, list[dict]] = {}       # exact-case type-like (all languages)
    real_by_label_ci: dict[str, list[dict]] = {}    # case-INSENSITIVE-language reals only
    func_by_label: dict[str, list[dict]] = {}       # top-level function defs (#1781)
    stubs: list[dict] = []

    for node in nodes:
        key = _node_label_key(node)
        if not key:
            continue
        if node.get("source_file"):
            if _is_type_like_definition(node):
                # Match stubs case-SENSITIVELY: a `Path` reference must not rewire to a
                # `PATH` env var (#1581). Fold only for genuinely case-insensitive
                # languages, where `foo` legitimately resolves to `Foo`.
                real_by_label.setdefault(key, []).append(node)
                if _lang_is_case_insensitive(node.get("source_file")):
                    real_by_label_ci.setdefault(
                        _node_label_key(node, fold=True), []).append(node)
            elif _is_top_level_function_definition(node):
                func_by_label.setdefault(key, []).append(node)
            continue
        if node.get("_cpp_std"):
            continue  # the standard library's own type: never a project symbol (#5219)
        stubs.append(node)

    # Language families referencing each stub, for the function-merge guard (#1781):
    # a cross-module `references` edge to a function used to dangle on a sourceless
    # name-only stub because functions were excluded as rewire targets. We now allow
    # a UNIQUE function definition to absorb it, but only when it shares a language
    # family with the stub's referrers — so a Python `get_db` reference can't bind to
    # a unique Go `get_db()` (mirrors the #1718/#1749 interop guard).
    stub_ids = {str(s.get("id")) for s in stubs if s.get("id")}
    stub_families: dict[str, set] = {}
    supertype_stub_ids: set[str] = set()  # stubs used as a base type — never a function
    _SUPERTYPE_RELATIONS = {"inherits", "implements", "extends"}
    for edge in edges:
        rel = edge.get("relation")
        for endpoint in ("source", "target"):
            nid = edge.get(endpoint)
            if nid in stub_ids:
                fam = _lang_family(edge.get("source_file"))
                if fam is not None:
                    stub_families.setdefault(str(nid), set()).add(fam)
                # A stub referenced as a supertype must resolve to a class/type,
                # not a same-named function (you don't inherit from a function).
                if endpoint == "target" and rel in _SUPERTYPE_RELATIONS:
                    supertype_stub_ids.add(str(nid))

    remap: dict[str, str] = {}
    # #5240: every crate's `use crate::…::X` points at the same bare stub id, but each
    # stub resolves within its own file's crate. A Rust edge takes its own file's
    # answer, so one crate's X is never handed to another crate.
    file_remap: dict[tuple[str, str], str | None] = {}
    for stub in stubs:
        stub_id = str(stub.get("id", ""))
        if not stub_id:
            continue
        candidates = in_stub_crate(stub, real_by_label.get(_node_label_key(stub), []))
        if len(candidates) > 1 and all(
            _lang_family(c.get("source_file")) == "rust" for c in candidates
        ):
            # #4283: a Rust type with `impl` blocks in other files has one node per
            # file, but only its struct/enum/trait declaration carries
            # `_rust_declaration_count`. Exactly one declaration in total is one
            # type, so bind to it. Two or more (in separate nodes, or folded into
            # one node by same-file inline modules) stay ambiguous and keep the
            # stub, the same rule as the split-impl-block pass. The marker only
            # tells a Rust declaration from a Rust impl block, so a same-named
            # candidate in another language leaves the stub alone.
            declared = [c for c in candidates if c.get("_rust_declaration_count")]
            if len(declared) == 1 and declared[0].get("_rust_declaration_count") == 1:
                candidates = declared
        if len(candidates) != 1:
            # No unique exact type match — fall back to a case-insensitive match, but
            # only against case-insensitive-language definitions (so a case-sensitive
            # `PATH` can never absorb a `Path` reference).
            candidates = in_stub_crate(
                stub, real_by_label_ci.get(_node_label_key(stub, fold=True), []))
        if len(candidates) != 1:
            # #1781: no unique type — try a unique top-level FUNCTION definition,
            # gated by (a) the stub not being used as a supertype and (b) a
            # language-family match with the stub's referrers.
            fcands = in_stub_crate(stub, func_by_label.get(_node_label_key(stub), []))
            if len(fcands) == 1 and stub_id not in supertype_stub_ids:
                fams = stub_families.get(stub_id, set())
                cand_fam = _lang_family(fcands[0].get("source_file"))
                if not fams or cand_fam is None or cand_fam in fams:
                    candidates = fcands
        resolved: str | None = None
        if len(candidates) == 1:
            target_id = candidates[0].get("id")
            if isinstance(target_id, str) and target_id and target_id != stub_id:
                resolved = target_id
        origin = str(stub.get("origin_file", ""))
        if origin.endswith(".rs"):
            # Two stubs of one file that disagree leave that file's edges unbound.
            key = (stub_id, origin)
            file_remap[key] = resolved if file_remap.get(key, resolved) == resolved else None
        if resolved is not None:
            remap[stub_id] = resolved

    # SQL: a table no file defines is one table however many files read it, so the
    # per-file stubs of one name fold into a single node.
    sql_stubs: dict[str, list[str]] = {}
    real_by_id = {node.get("id"): node for node in nodes if node.get("source_file")}
    for stub in stubs:
        stub_id = str(stub.get("id", ""))
        if not stub_id or not str(stub.get("origin_file", "")).lower().endswith(".sql"):
            continue
        if _lang_family(real_by_id.get(remap.get(stub_id), {}).get("source_file")) not in (None, "sql"):
            del remap[stub_id]  # a same-named definition in another language is not this table
        if stub_id not in remap:
            sql_stubs.setdefault(_sql_norm_ident(str(stub.get("label", ""))), []).append(stub_id)
    for stub_ids in sql_stubs.values():
        survivor = min(stub_ids)  # not the first seen: that would follow the file order
        for stub_id in stub_ids:
            if stub_id != survivor:
                remap[stub_id] = survivor

    if not remap:
        return

    by_id = {node.get("id"): node for node in nodes if node.get("id")}
    csharp_scoped_relations = {"inherits", "implements", "references", "imports"}

    def _names_own_builtin_base(edge: dict, stub_id: str, remapped_id: str) -> bool:
        r"""#2812: `class FooApiException extends \Exception` names PHP's own global
        built-in, so a same-named class defined in another language cannot be what
        it refers to — yet the bare name was scoped by nothing and the unique
        TypeScript `Exception` absorbed the stub, leaving a PHP class inheriting
        from a TS one.

        Decided per EDGE rather than per stub: one sourceless `Exception` stub
        collects referrers from every language that names it, and the TypeScript
        referrers must still rewire onto the TypeScript class.

        `_cross_language_candidate` is the same per-edge rule for every label
        (#2207). A missing base stays on the stub instead of attaching to a
        same-named type in another language.
        """
        if edge.get("relation") not in _SUPERTYPE_RELATIONS:
            return False
        edge_fam = _lang_family(edge.get("source_file"))
        if edge_fam is None:
            return False
        label = str(by_id.get(stub_id, {}).get("label", "")).strip()
        if _lang_is_case_insensitive(edge.get("source_file")):
            builtins = _LANGUAGE_BUILTIN_BASE_CLASSES_CI.get(edge_fam, frozenset())
            label = label.lower()
        else:
            builtins = _LANGUAGE_BUILTIN_BASE_CLASSES.get(edge_fam, frozenset())
        if label not in builtins:
            return False
        target_fam = _lang_family(by_id.get(remapped_id, {}).get("source_file"))
        return target_fam is not None and target_fam != edge_fam

    def _cross_language_candidate(edge: dict, remapped_id: str) -> bool:
        """Refuse a unique candidate whose language family differs from the edge.

        Unknown families are left alone, matching the function-path guard.
        One stub can still rewire a same-family referrer.
        """
        edge_fam = _lang_family(edge.get("source_file"))
        cand_fam = _lang_family(by_id.get(remapped_id, {}).get("source_file"))
        return (
            edge_fam is not None
            and cand_fam is not None
            and edge_fam != cand_fam
        )

    def _scoped_by_a_use(stub: dict) -> bool:
        """A `use` that names this crate or a scanned crate vouches for the stub."""
        roots = stub.get("_rust_use_roots") or []
        return "crate" in roots or bool(set(roots) & workspace_crates)

    # A Rust stub bound by its label alone is a guess: no `use` that names a corpus
    # crate vouches for it (#4699).
    rust_by_name_only = {
        stub_id for stub_id in remap
        if str(by_id.get(stub_id, {}).get("origin_file", "")).endswith(".rs")
        and not _scoped_by_a_use(by_id.get(stub_id, {}))
    } - {edge.get("target") for edge in edges if edge.get("_rust_use_name")}

    for edge in edges:
        is_csharp_scoped_edge = (
            _is_dotnet_source_file(str(edge.get("source_file", "")))
            and edge.get("relation") in csharp_scoped_relations
        )
        source = edge.get("source")
        if source in remap:
            remapped_source = remap[str(source)]
            if not (
                is_csharp_scoped_edge
                and _is_cs_file(str(by_id.get(remapped_source, {}).get("source_file", "")))
            ) and not _cross_language_candidate(edge, remapped_source):
                edge["source"] = remapped_source
        target = edge.get("target")
        own_key = (str(target), str(edge.get("source_file", "")))
        if own_key in file_remap:
            remapped_target = file_remap[own_key]  # None: this file's stub found no match
        else:
            remapped_target = remap.get(str(target))
        if remapped_target is not None:
            if not (
                is_csharp_scoped_edge
                and _is_cs_file(str(by_id.get(remapped_target, {}).get("source_file", "")))
            ) and not _names_own_builtin_base(
                edge, str(target), remapped_target
            ) and not _cross_language_candidate(edge, remapped_target):
                edge["target"] = remapped_target
                if target in rust_by_name_only:
                    edge["confidence"] = "INFERRED"

    referenced = {x for e in edges for x in (e.get("source"), e.get("target"))}
    drop_ids = {stub_id for stub_id in remap if stub_id not in referenced}
    nodes[:] = [node for node in nodes if node.get("id") not in drop_ids]


UNRESOLVED_CALLS_KEY = "unresolved_calls"

_MAX_PARKED_CALLS_PER_NODE = 64


def _park_unresolved_member_call(
    caller_node: dict | None,
    callee: str,
    receiver_type: str,
    lang: str,
    raw_call: dict,
) -> None:
    """Keep a member call whose receiver type is declared nowhere in this corpus.

    A single-repo build can only bind ``obj.method()`` when the receiver's type is
    declared in the same build, so a call into another repository is dropped with
    the receiver type already in hand and nothing about it reaches ``graph.json``
    — the one artifact ``merge-graphs`` and ``global add`` consume. Parking the
    pair on the caller node lets a merged graph finish the edge (#3152).

    The payload carries names only, never node ids: ids are rewritten by the
    remaps and again by the repo prefixing, and a stale id inside metadata would
    fail silently (#3150 was that bug). Names survive every rewrite.
    """
    if not caller_node or not callee or not receiver_type:
        return
    metadata = caller_node.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        return
    parked = metadata.setdefault(UNRESOLVED_CALLS_KEY, [])
    if not isinstance(parked, list) or len(parked) >= _MAX_PARKED_CALLS_PER_NODE:
        return
    callee, receiver_type = str(callee), str(receiver_type)
    # The argument count tells overloads of one name apart after the merge
    # (#5251); calls without one (most languages) keep the old key.
    arity = raw_call.get("arity")
    arity = arity if isinstance(arity, int) and not isinstance(arity, bool) else None
    for previous in parked:
        if (
            isinstance(previous, dict)
            and previous.get("callee") == callee
            and previous.get("receiver_type") == receiver_type
            and previous.get("arity") == arity
        ):
            return
    entry: dict[str, object] = {"callee": callee, "receiver_type": receiver_type, "lang": lang}
    if arity is not None:
        entry["arity"] = arity
    location = raw_call.get("source_location")
    if location:
        entry["line"] = str(location)
    call_file = raw_call.get("source_file")
    if call_file:
        entry["file"] = str(call_file)
    parked.append(entry)


def _stamp_python_fixture_paths(per_file: "list[dict | None]", root: Path) -> None:
    """Repo-relative locations for the pytest-fixture arm of
    _resolve_python_member_calls. A re-extracted file carries absolute paths while
    an unchanged file's context node (changed-files rebuild) is repo-relative; the
    arm walks directories, so it gets one form. In memory only: results were cached
    before resolution."""
    def rel(source_file: str) -> str:
        path = Path(source_file)
        if not path.is_absolute():
            return path.as_posix()
        try:
            return path.resolve().relative_to(root).as_posix()
        except (OSError, ValueError):
            return path.as_posix()

    for result in per_file:
        if not result:
            continue
        for rc in result.get("raw_calls", []):
            if rc.get("_python_fixture_param") and rc.get("source_file"):
                rc["_python_test_file"] = rel(str(rc["source_file"]))
        located = {n["id"]: rel(str(n["source_file"])) for n in result.get("nodes", [])
                   if n.get("_py_fixture") and n.get("source_file")}
        if located:
            result["_python_fixture_files"] = located


def _resolve_python_member_calls(
    per_file: list[dict],
    all_nodes: list[dict],
    all_edges: list[dict],
) -> None:
    """Resolve cross-file Python qualified class-method calls (``ClassName.method()``)
    to the class-qualified method node (#1446).

    The shared cross-file call pass drops every ``is_member_call`` because a bare
    method name (``log``) collides across the corpus and inflates god-nodes
    (#543/#1219). That guard is right for *instance* calls (``obj.method()``) but
    misses *class-qualified* calls (``ClassName.method()``), where the receiver is
    an explicitly-named class — an exact, unambiguous reference. This pass uses the
    receiver captured by the extractor, and when it is a capitalized name resolving
    to exactly one class node that owns the called method, emits an EXTRACTED
    ``calls`` edge. Purely additive (only member calls the shared pass skipped),
    with a single-definition god-node guard.

    Must run after id-disambiguation so node ids and caller_nids are final.
    """
    def _key(label: str) -> str:
        return re.sub(r"[^a-zA-Z0-9]+", "", str(label)).lower()

    def _is_python_file(source_file: object) -> bool:
        # The effective suffix honours a `.graphifyrc` language override. Only a
        # suffix another extractor owns is rejected: an extensionless file (a
        # shebang script), an unknown suffix, or a raw call that names no file
        # passes, as before the gate.
        suffix = effective_suffix(str(source_file or ""))
        if suffix.lower() in (".py", ".pyi"):
            return True
        return suffix not in _DISPATCH and suffix.lower() not in _DISPATCH

    node_by_id: dict[str, dict] = {n.get("id"): n for n in all_nodes}

    # A class owns methods: it is the source of one or more `method` edges. Index
    # class label -> owning class node ids (len != 1 is the god-node guard), and
    # (class_node_id, method_key) -> method_node_id.
    class_def_nids: dict[str, list[str]] = {}
    method_index: dict[tuple[str, str], list[str]] = {}
    owner_of: dict[str, str] = {}
    for e in all_edges:
        if e.get("relation") != "method":
            continue
        src, tgt = e.get("source"), e.get("target")
        if src and tgt:
            owner_of[tgt] = src
        cnode = node_by_id.get(src)
        # Only Python classes are candidates: a Swift `Inner` must not trip the
        # single-definition guard for a Python `Inner`.
        if cnode is not None and _is_python_file(cnode.get("source_file")):
            class_def_nids.setdefault(_key(cnode.get("label", "")), []).append(src)
        tnode = node_by_id.get(tgt)
        if tnode is not None:
            slot = method_index.setdefault((src, _key(tnode.get("label", ""))), [])
            if tgt not in slot:
                slot.append(tgt)

    def _method_of(cls: str, callee: str) -> "str | None":
        # The key folds case and drops `_`, so `run()` and `_run()` of one class
        # share it; Python names are exact. Among several, the one named exactly
        # `callee` is the call's target, and none or two of them is no edge, as
        # in the module arm below (#4577).
        hits = method_index.get((cls, _key(callee)), [])
        if len(hits) > 1:
            hits = [
                m for m in hits
                if str(node_by_id.get(m, {}).get("label", "")).strip().lstrip(".").removesuffix("()") == callee
            ]
        return hits[0] if len(hits) == 1 else None

    # A class with N methods produced N entries; collapse to a unique set. (No
    # early return when there are no classes: the module arm below resolves
    # `module.func()` where the callable is a plain function, not a method.)
    for k in list(class_def_nids):
        class_def_nids[k] = sorted(set(class_def_nids[k]))

    all_raw_calls: list[dict] = []
    for result in per_file:
        all_raw_calls.extend(result.get("raw_calls", []))

    # Module-alias arm index (#1883): `module.func()` where `module` is imported.
    # Key on stable node ids, not source_file strings (source_file is relativized
    # by the CLI id-remap pass but raw_calls keep their original path, so a string
    # join would miss under an explicit cache_root). The `imports` edge's source
    # is the caller's own file node; `contains` maps a file node to its children.
    contains_children: dict[str, dict[str, list[str]]] = {}
    # The same children by exact name, for a folded key several of them share.
    contains_exact: dict[tuple[str, str], list[str]] = {}
    file_of_node: dict[str, str] = {}
    for e in all_edges:
        if e.get("relation") == "contains":
            src, tgt = e.get("source"), e.get("target")
            tnode = node_by_id.get(tgt)
            if tnode is not None:
                label = str(tnode.get("label", ""))
                contains_children.setdefault(src, {}).setdefault(
                    _key(label), []).append(tgt)
                contains_exact.setdefault((src, label.strip("()").lstrip(".")), []).append(tgt)
                file_of_node[tgt] = src
    imported_by_filenode: dict[str, set[str]] = {}
    # Local alias bound by `as` on a specific import edge (#2082): `from pkg import
    # mod as alias` / `import pkg.mod as alias` bind `alias`, not `mod`'s own stem,
    # to the module in the importing file. Keyed by (importing file, target module)
    # so two files aliasing the same module differently each match their own.
    import_alias_by_filenode: dict[str, dict[str, str]] = {}
    external_plain_imports: dict[str, dict[str, list[str]]] = {}
    for e in all_edges:
        if e.get("relation") in ("imports", "imports_from"):
            imported_by_filenode.setdefault(e.get("source"), set()).add(e.get("target"))
            alias = e.get("local_alias")
            if alias:
                import_alias_by_filenode.setdefault(e.get("source"), {})[e.get("target")] = _key(alias)
        if e.get("relation") == "imports" and e.get("_python_plain_import") is True:
            src, target = e.get("source"), e.get("target")
            if not isinstance(src, str) or not isinstance(target, str):
                continue
            if target in node_by_id or target in contains_children or target in file_of_node:
                continue
            binding = e.get("local_alias") or target
            if isinstance(binding, str):
                external_plain_imports.setdefault(src, {}).setdefault(binding, []).append(target)

    def _module_stem_key(nid: str) -> str:
        n = node_by_id.get(nid)
        if not n:
            return ""
        sf = n.get("source_file") or ""
        stem = Path(sf).stem if sf else ""
        return _key(stem or n.get("label", ""))

    existing_pairs = {(e.get("source"), e.get("target")) for e in all_edges}
    # A dispatch-table value is only pre-empted by an edge that already says the
    # caller reaches the target. An `imports` edge from the file to the same symbol
    # is expected and must not hide it (the generic resolver's call_like_pairs).
    call_like_pairs = {
        (e.get("source"), e.get("target")) for e in all_edges
        if e.get("relation") in ("calls", "indirect_call")
    }
    # A method hangs off its class (`method` edge), not its file (`contains`), so
    # the typed-receiver arm finds a method caller's file through its class.
    method_class: dict[str, str] = {}
    for e in all_edges:
        src, tgt = e.get("source"), e.get("target")
        if e.get("relation") == "method" and isinstance(src, str) and isinstance(tgt, str):
            method_class[tgt] = src

    # pytest fixture nodes by name, for the fixture arm, with their repo-relative
    # file: stamped on re-extracted files (_stamp_python_fixture_paths), already
    # relative on an unchanged file's context node.
    fixture_locations: dict[str, str] = {}
    for result in per_file:
        fixture_locations.update(result.get("_python_fixture_files") or {})
    fixtures_by_name: dict[str, list[tuple[str, dict]]] = {}
    for n in all_nodes:
        if n.get("_py_fixture") and n.get("source_file"):
            where = fixture_locations.get(n["id"]) or str(n["source_file"]).replace("\\", "/")
            name = str(n.get("label", "")).strip().lstrip(".").removesuffix("()")
            fixtures_by_name.setdefault(name, []).append((where, n))

    def _nearest_fixture(test_file: str, name: str) -> dict | None:
        # pytest's order: the module itself, then the conftest.py of its
        # directory and of each directory above it; the nearest one wins.
        candidates = fixtures_by_name.get(name, [])
        if not test_file or not candidates:
            return None
        here = [n for where, n in candidates if where == test_file]
        directory = test_file
        while not here:
            parent = posixpath.dirname(directory)
            if parent == directory:
                return None
            directory = parent
            conftest = posixpath.join(directory, "conftest.py") if directory else "conftest.py"
            here = [n for where, n in candidates if where == conftest]
            if not directory:
                break
        if here:
            return here[0] if len(here) == 1 else None
        return None

    def _file_node(nid: str) -> "str | None":
        # Climb `contains` / `method` parents to the top, which is the file: a
        # nested function's `contains` parent is its enclosing function, not the
        # file, so stopping at the first parent compared a function to a file.
        seen: set[str] = set()
        parent: "str | None" = None
        while nid and nid not in seen:
            seen.add(nid)
            up = file_of_node.get(nid) or method_class.get(nid)
            if not up:
                return parent
            parent = nid = up
        return None

    resolved_call_sites: dict[tuple[str, tuple[int, ...]], set[str]] = {}

    def _emit_call(
        caller: str, target_nid: "str | None", rc: dict, inferred: bool = False
    ) -> None:
        if not target_nid or target_nid == caller:
            return
        target_file = node_by_id.get(target_nid, {}).get("source_file")
        if target_file and not _is_python_file(target_file):
            # Python callers bind Python definitions only: `Inner.go()` in a .py
            # file must not reach a Swift `Inner`, nor `SwiftArray.make()` a
            # Swift node labelled `Swift.Array`. Stubs and external modules
            # carry no file.
            return
        if rc.get("indirect"):
            # `module.func` listed in a dispatch table: referenced as a value, not
            # invoked, so the same INFERRED `indirect_call` the bare-name path emits,
            # and only to a real callable, never a class used as a value (#2137).
            if (caller, target_nid) in call_like_pairs:
                return
            if not node_by_id.get(target_nid, {}).get("_callable") or node_by_id.get(target_nid, {}).get("_callable_class"):
                return
            call_like_pairs.add((caller, target_nid))
            existing_pairs.add((caller, target_nid))
            all_edges.append({
                "source": caller,
                "target": target_nid,
                "relation": "indirect_call",
                "context": rc.get("context", "collection"),
                "confidence": "INFERRED",
                "confidence_score": 0.85,
                "source_file": rc.get("source_file", ""),
                "source_location": rc.get("source_location"),
                "weight": 1.0,
            })
            return
        if rc.get("_python_attr_read"):
            # An attribute read only runs a property getter, and only the one it
            # spells: _key() folds `_items` into `items`, so compare the name.
            target = node_by_id.get(target_nid, {})
            label = str(target.get("label", "")).strip().lstrip(".").removesuffix("()")
            if not target.get("_py_property") or label != rc.get("callee"):
                return
        elif rc.get("_python_call_site"):
            # Record the precise producer before pair deduplication. A same-line
            # argument call must never stand in for the assigned factory itself.
            site = (caller, tuple(rc["_python_call_site"]))
            resolved_call_sites.setdefault(site, set()).add(target_nid)
        if (caller, target_nid) in existing_pairs:
            return
        existing_pairs.add((caller, target_nid))
        if not rc.get("_python_attr_read"):
            call_like_pairs.add((caller, target_nid))
        # EXTRACTED: a qualified call (`ClassName.method()` or `module.func()`) is
        # an explicit, unambiguous static reference resolved to exactly one
        # definition (each arm applies a single-definition god-node guard).
        # INFERRED: a typed-receiver arm (a `self.X` field from its binding (#2860),
        # or an annotated/constructor-bound local), where the receiver's class came
        # from the binding rather than the call itself.
        all_edges.append({
            "source": caller,
            "target": target_nid,
            # A property read runs the getter but is not a call site: `references`,
            # as for C# member reads (#3120), so call-graph queries stay calls only.
            "relation": "references" if rc.get("_python_attr_read") else "calls",
            "context": "property_read" if rc.get("_python_attr_read") else "call",
            "confidence": "INFERRED" if inferred else "EXTRACTED",
            "confidence_score": 0.85 if inferred else 1.0,
            "source_file": rc.get("source_file", ""),
            "source_location": rc.get("source_location"),
            "weight": 1.0,
        })

    # A changed-files rebuild resolves only its own batch, so a base class that lives
    # in an unchanged file is still a name stub here, while a full build has already
    # rewired it to the unique definition. Run that same rewire on COPIES of the
    # inherits edges so both builds walk the same chain; the real edges are untouched.
    inherits_edges = [dict(e) for e in all_edges if e.get("relation") == "inherits"]
    if any(not node_by_id.get(str(e.get("target")), {}).get("source_file") for e in inherits_edges):
        _rewire_unique_stub_nodes(list(all_nodes), inherits_edges)
    bases_of: dict[str, list[str]] = {}
    for e in inherits_edges:
        src, tgt = e.get("source"), e.get("target")
        if isinstance(src, str) and isinstance(tgt, str):
            bases_of.setdefault(src, [])
            if tgt not in bases_of[src]:
                bases_of[src].append(tgt)

    def _inherited_method(caller: str, callee: str, skip_own: bool) -> "str | None":
        # `self.m()` / `cls.m()` / `super().m()` whose `m` lives on a base class in
        # another file: the in-file pass only walks bases declared in the same file.
        # Walk a single-inheritance chain only; stop (no edge) at a class with two
        # or more bases (MRO order across files is not modelled), a base the edge
        # list cannot show, or a base outside the corpus. The caller's own base must
        # also be defined in or imported by the caller's file. Further hops trust the
        # `inherits` edges: a changed-files rebuild carries an unchanged class's
        # inherits edges but not its imports, and both builds must walk alike.
        # The first class owning `m` wins, as in the MRO.
        cls = method_class.get(caller)
        seen: set[str] = set()
        first_hop = True
        while cls and cls not in seen:
            seen.add(cls)
            if not skip_own:
                hit = _method_of(cls, callee)
                if hit:
                    return hit
            skip_own = False
            if (node_by_id.get(cls, {}).get("metadata") or {}).get("python_opaque_bases"):
                return None
            bases = bases_of.get(cls, [])
            if len(bases) != 1 or bases[0] == cls:
                return None
            base = bases[0]
            cls_file, base_file = _file_node(cls), _file_node(base)
            if cls_file is None or base_file is None or not node_by_id.get(base, {}).get("source_file"):
                return None
            if first_hop:
                imported = imported_by_filenode.get(cls_file, set())
                if not (base_file == cls_file or base in imported or base_file in imported):
                    return None
            first_hop = False
            cls = base
        return None

    factory_receivers: list[dict] = []
    # Dispatch-table values (`indirect`) go last, so a direct call to the same target
    # claims the pair as `calls` whichever comes first in the body. Both halves keep
    # their source order.
    for rc in [r for r in all_raw_calls if not r.get("indirect")] + [r for r in all_raw_calls if r.get("indirect")]:
        if rc.get("_ambiguous_python_import"):
            continue
        if not rc.get("is_member_call"):
            continue
        if not _is_python_file(rc.get("source_file")):
            # Python callers only: a Swift `Inner.go()` must not bind a Python
            # `Inner`, nor `SwiftArray.make()` a Swift `Swift.Array`; other
            # languages bind their member calls in their own passes.
            continue
        receiver = rc.get("receiver")
        callee = rc.get("callee")
        caller = rc.get("caller_nid")
        # A dispatch-table `module.func` value takes the module arm only: its
        # receiver is a bare name the extractor already checked is not a local.
        if rc.get("indirect") and not (receiver and callee and caller and not receiver[:1].isupper()):
            continue
        if not rc.get("indirect") and receiver in ("self", "cls", "super") and callee and caller and not rc.get("_python_super_args"):
            target = _inherited_method(caller, callee, skip_own=receiver == "super")
            if target:
                # Same rule as the in-file base walk (_self_call_target), across files.
                _emit_call(caller, target, rc)
                continue
        attr_type = rc.get("_python_self_attr_type")
        if attr_type and callee and caller and not rc.get("indirect"):
            # `self.X.m()` with X bound to one class (#2860): only a unique class
            # the caller's own file defines or imports, and only if it owns `m`.
            class_nids = class_def_nids.get(_key(attr_type), [])
            caller_file = file_of_node.get(owner_of.get(caller, ""))
            if len(class_nids) == 1 and caller_file is not None and (
                    file_of_node.get(class_nids[0]) == caller_file
                    or class_nids[0] in imported_by_filenode.get(caller_file, ())):
                method_nid = _method_of(class_nids[0], callee)
                _emit_call(caller, method_nid, rc, inferred=True)
            continue
        if not receiver or not callee or not caller:
            continue
        if rc.get("_python_receiver_factory"):
            factory_receivers.append(rc)
            continue
        # External modules have no parsed member definition. The extractor's
        # present-false lexical fact and one exact plain import are both needed;
        # older cached facts, from-imports, and ambiguous bindings fail closed.
        if rc.get("_python_receiver_shadowed") is False:
            caller_file = file_of_node.get(caller)
            targets = (external_plain_imports.get(caller_file, {}).get(receiver, [])
                       if caller_file is not None else [])
            if len(targets) == 1:
                _emit_call(caller, targets[0], rc)
                continue
            if targets:
                continue
        if rc.get("_python_fixture_param"):
            # Fixture arm: `runner.invoke()` in a test whose parameter `runner` is a
            # pytest fixture. pytest's lookup: the caller's own module, then the
            # conftest.py of its directory and of each directory above it; the
            # nearest definition wins, a typed or not. Its returned class goes
            # through the typed-receiver gate below, judged from the FIXTURE's
            # file, which is the one importing the class.
            fixture = _nearest_fixture(str(rc.get("_python_test_file") or ""), receiver)
            fixture_type = fixture.get("_py_fixture") if fixture is not None else None
            if fixture is not None and fixture_type and fixture_type != PYTEST_FIXTURE_UNTYPED:
                class_nids = class_def_nids.get(_key(fixture_type), [])
                fixture_file = _file_node(fixture["id"])
                if len(class_nids) == 1 and fixture_file is not None:
                    cls = class_nids[0]
                    imported = imported_by_filenode.get(fixture_file, set())
                    cls_file = _file_node(cls)
                    if cls_file == fixture_file or cls in imported or (cls_file is not None and cls_file in imported):
                        _emit_call(caller, _method_of(cls, callee), rc, inferred=True)
            continue
        receiver_type = rc.get("receiver_type")
        if receiver_type and (not receiver[:1].isupper() or rc.get("_python_module_instance")):
            # Typed-receiver arm: `request.read()` where the extractor typed the
            # local or parameter `request` from an annotation (`request: Request`)
            # or a constructor binding (`client = Client(...)`, `with Client() as
            # client`). Same origin gate as the TypeScript arm (#2553): the class
            # must be the only class of that name AND be defined in the caller's
            # file, imported by name into it, or inside a module it imports;
            # otherwise emit nothing. The method must be the class's own. A typed
            # local is never an imported module, so the module arm is skipped.
            class_nids = class_def_nids.get(_key(receiver_type), [])
            if rc.get("_python_module_instance"):
                class_nids = [nid for nid in class_nids
                              if node_by_id[nid].get("label") == receiver_type]
            caller_file = _file_node(caller)
            if len(class_nids) == 1 and caller_file is not None:
                cls = class_nids[0]
                imported = imported_by_filenode.get(caller_file, set())
                cls_file = _file_node(cls)
                if cls_file == caller_file or cls in imported or (cls_file is not None and cls_file in imported):
                    _emit_call(caller, _method_of(cls, callee), rc, inferred=True)
            continue
        if receiver[:1].isupper():
            # Class arm (#1446): a capitalized receiver is a class reference; an
            # instance (`self`, `obj`) never collides with a same-spelled class.
            class_nids = class_def_nids.get(_key(receiver), [])
            if len(class_nids) != 1:  # absent or ambiguous -> bail (god-node guard)
                continue
            _emit_call(caller, _method_of(class_nids[0], callee), rc)
        else:
            # Module arm (#1883): a lowercase receiver may be an imported module.
            # Resolve it against the modules imported into the caller's own file
            # (so `self`/`obj`/local instances, which are not imported modules,
            # never match), then to the single callable that module contains. A
            # receiver also matches the local alias bound on that import edge
            # (#2082), so an aliased import resolves the same as the bare name.
            rkey = _key(receiver)
            caller_file = _file_node(caller)
            if caller_file is None and rc.get("indirect") and caller in imported_by_filenode and caller not in file_of_node:
                caller_file = str(caller)  # a module-level dispatch table: the caller IS the file
            file_aliases = import_alias_by_filenode.get(caller_file, {})
            mods = [t for t in imported_by_filenode.get(caller_file, ())
                    if t in contains_children
                    and t not in file_of_node
                    and (_module_stem_key(t) == rkey or file_aliases.get(t) == rkey)]
            if len(mods) != 1:  # not an imported module, or ambiguous -> bail
                continue
            children = contains_children[mods[0]].get(_key(callee), [])
            if len(children) > 1:
                # The key folds case and drops `_`, so `dataclass_schema()` and
                # `class DataclassSchema` share it; Python names are exact. Among
                # them, the one named exactly `callee` is the call's target.
                children = contains_exact.get((mods[0], callee), [])
            if len(children) != 1:  # absent or ambiguous callable -> bail
                continue
            _emit_call(caller, children[0], rc)

    # A local bound to a uniquely resolved method call may take the method's
    # scalar return annotation. Container/union/unknown return types do not name
    # one class here, and rebinding/shadowing was already rejected by the extractor.
    return_classes: dict[str, set[str]] = {}
    class_ids = {nid for group in class_def_nids.values() for nid in group}
    for edge in all_edges:
        if edge.get("relation") == "references" and edge.get("context") == "return_type":
            # The AST must also identify one scalar class. Looking only at
            # reference edges would misread `Task | int` as Task: builtins have
            # no class node and are deliberately omitted from type references.
            if not node_by_id.get(edge["source"], {}).get("_py_return_type"):
                continue
            return_classes.setdefault(edge["source"], set()).add(edge["target"])
    for rc in factory_receivers:
        site = (rc["caller_nid"], tuple(rc["_python_receiver_factory"]))
        producers = resolved_call_sites.get(site, set())
        if len(producers) != 1:
            continue
        classes = return_classes.get(next(iter(producers)), set())
        if len(classes) != 1:
            continue
        cls = next(iter(classes))
        if cls in class_ids:
            # method_index is list-valued since #4734; resolve the exact-spelled
            # method via _method_of rather than passing the raw candidate list.
            _emit_call(rc["caller_nid"], _method_of(cls, rc["callee"]), rc, inferred=True)


# Every suffix the TS/JS extractors claim, so a pure-ESM (`.mjs`) repo still activates
# the member-call resolver below.
_JS_TS_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")


def _resolve_typescript_member_calls(
    per_file: list[dict],
    all_nodes: list[dict],
    all_edges: list[dict],
) -> None:
    """Resolve cross-file TS/JS member calls via constructor-injection type tables (#1316).

    ``this.repo.findById()`` drops out in the shared cross-file pass because bare
    ``findById`` collides across the corpus (god-node guard).  TS constructors with
    parameter-property modifiers (``private repo: IUserRepository``) produce a
    per-file type table mapping field names to their declared types.  This pass
    looks up the receiver field's type, finds a single-definition class/interface
    owning a method with the callee name, and emits a ``calls`` edge — EXTRACTED
    when the receiver names the type in source (``Type.method()``), INFERRED when
    the type came from the table (the Swift/C#/Java tiering).

    Origin gate (#2553): a name-only match is not evidence the caller can even
    see the matched type. ``import type { Repo } from 'external-pkg'`` plus
    ``this.repo.save()`` must not fabricate an edge to an unrelated local
    ``class Repo`` in another file. The matched type must be origin-verified:
    defined in the caller's own file, a named import of the caller's file, or
    contained in a module the caller's file imports. Otherwise EMIT NOTHING —
    a false call edge is worse than a missing one (the C++ resolver's bar).

    A receiver typed to a class this corpus declares nowhere is parked on the caller
    for a merged graph to finish (#3152); the gate above never sees it, since it only
    vets a name that did match locally.
    """
    def _key(label: str) -> str:
        return re.sub(r"[^a-zA-Z0-9]+", "", str(label)).lower()

    type_table_by_file: dict[str, dict[str, str]] = {}
    for result in per_file:
        tt = result.get("ts_type_table")
        if tt and tt.get("path"):
            type_table_by_file[tt["path"]] = tt.get("table", {})
    # Class fields live on class nodes (`_ts_fields`). One id can carry several
    # nodes (`class UsecaseVisitor` and `const usecaseVisitor` fold together), so
    # gather the fields of every node with that id.
    ts_fields_by_id: dict[tuple[str, bool], dict[str, str]] = {}
    for n in all_nodes:
        for static, attr in ((False, "_ts_fields"), (True, "_ts_static_fields")):
            for fname, ftype in (n.get(attr) or {}).items():
                ts_fields_by_id.setdefault((str(n.get("id")), static), {}).setdefault(fname, ftype)
    has_legacy_receiver_evidence = bool(type_table_by_file or ts_fields_by_id)
    if not has_legacy_receiver_evidence and not any(
        call.get("_ts_property_receiver")
        for result in per_file for call in result.get("raw_calls", ())
    ):
        return

    contained = {e.get("target") for e in all_edges if e.get("relation") == "contains"}

    # Only the JS/TS interop family declares a type this receiver can hold (SFC script
    # blocks included). A same-named class in another language must neither answer nor
    # hide from the parking branch that nothing local declares the name.
    type_def_nids: dict[str, list[str]] = {}
    node_by_id: dict[str, dict] = {}
    for n in all_nodes:
        node_by_id[n.get("id")] = n
        if (_lang_family(n.get("source_file")) == "jsts"
                and n.get("id") in contained and _is_type_like_definition(n)):
            type_def_nids.setdefault(_key(n.get("label", "")), []).append(n["id"])

    method_index: dict[tuple[str, str], str] = {}
    # Exact member name -> node. `_key` drops `_`/`$`/`#`, and since #4475
    # `updateHash` / `_updateHash` are two nodes of one class, so the exact
    # name is tried first and `_key` stays the fallback.
    method_exact: dict[tuple[str, str], str] = {}
    # Keys more than one member normalizes to: the fallback can't tell them apart.
    method_key_ambiguous: set[tuple[str, str]] = set()
    class_of_method: dict[str, str] = {}
    for e in all_edges:
        if e.get("relation") != "method":
            continue
        src, tgt = e.get("source"), e.get("target")
        tnode = node_by_id.get(tgt)
        if tnode is not None:
            key = (src, _key(tnode.get("label", "")))
            if method_index.get(key, tgt) != tgt:
                method_key_ambiguous.add(key)
            method_index[key] = tgt
            method_exact[(src, str(tnode.get("label", "")).removesuffix("()").removeprefix("."))] = tgt
        if isinstance(src, str) and isinstance(tgt, str):
            class_of_method[tgt] = src

    # Origin maps (#2553), built like the Python resolver's module arm: key on
    # stable NODE ids, not source_file strings (raw_calls keep their original
    # pre-relativization paths, so a string join would miss under an explicit
    # cache_root). ``contains`` maps a node to its file node; a member call's
    # caller is usually a METHOD node, which hangs off its class via a ``method``
    # edge instead, so fold those through to the owning class's file.
    file_of_node: dict[str, str] = {}
    for e in all_edges:
        if e.get("relation") == "contains":
            file_of_node[e.get("target")] = e.get("source")
    for e in all_edges:
        if e.get("relation") == "method":
            owner_file = file_of_node.get(e.get("source"))
            if owner_file is not None:
                file_of_node.setdefault(e.get("target"), owner_file)
    # A property alias requires an exact type binding. Keep named symbol
    # imports distinct from the weaker module-import evidence used elsewhere.
    imported_by_filenode: dict[str, set[str]] = {}
    symbol_imports_by_filenode: dict[str, set[str]] = {}
    for e in all_edges:
        if e.get("relation") in ("imports", "imports_from"):
            imported_by_filenode.setdefault(e.get("source"), set()).add(e.get("target"))
        if e.get("relation") == "imports":
            source, target = e.get("source"), e.get("target")
            if isinstance(source, str) and isinstance(target, str):
                symbol_imports_by_filenode.setdefault(source, set()).add(target)

    # `class B extends A`: a field A declares is B's too. Bases are matched by
    # their node, else by a unique class of that label carrying fields.
    bases: dict[str, list[str]] = {}
    for e in all_edges:
        if e.get("relation") == "inherits":
            bases.setdefault(str(e.get("source")), []).append(str(e.get("target")))
    field_classes_by_key: dict[str, list[str]] = {}
    for n in all_nodes:
        if ((n.get("_ts_fields") or n.get("_ts_static_fields"))
                and n["id"] not in field_classes_by_key.get(_key(n.get("label", "")), [])):
            field_classes_by_key.setdefault(_key(n.get("label", "")), []).append(n["id"])

    def _field_type(class_nid: str, field: str, static: bool, depth: int = 0) -> tuple[str, str] | None:
        # (field type, the class that declares the field)
        found = ts_fields_by_id.get((class_nid, static), {}).get(field)
        if found:
            return found, class_nid
        if depth >= 8:
            return None
        for base in bases.get(class_nid, []):
            base_nid = base if (base, static) in ts_fields_by_id else None
            if base_nid is None:
                same = field_classes_by_key.get(_key(node_by_id.get(base, {}).get("label", "")), [])
                base_nid = same[0] if len(same) == 1 else None
            hit = _field_type(base_nid, field, static, depth + 1) if base_nid else None
            if hit:
                return hit
        return None

    all_raw_calls: list[dict] = []
    for result in per_file:
        all_raw_calls.extend(result.get("raw_calls", []))

    existing_pairs = {(e.get("source"), e.get("target")) for e in all_edges}
    for rc in all_raw_calls:
        if not rc.get("is_member_call"):
            continue
        receiver = rc.get("receiver")
        callee = rc.get("callee")
        caller = rc.get("caller_nid")
        if not receiver or not callee or not caller:
            continue
        property_receiver = rc.get("_ts_property_receiver")
        if property_receiver is None and not has_legacy_receiver_evidence:
            continue
        declaring_nid: str | None = None
        if property_receiver is not None:
            type_name, property_type_imported = property_receiver
            type_qualified = False
        elif receiver[:1].isupper():
            type_name = receiver
            type_qualified = True  # the receiver names the type in source
        else:
            type_qualified = False
            type_name = None
            owner_nid = class_of_method.get(caller) if rc.get("ts_this_field") else None
            if owner_nid is not None:
                # `this.x` in a method of a known class reads that class's fields
                # (declared, parameter properties, constructor assignments), then
                # its base classes': the file table would hand it another class's
                # field or a local that merely shares the name.
                hit = _field_type(owner_nid, str(receiver), bool(rc.get("ts_static_this")))
                type_name, declaring_nid = hit if hit else (None, None)
            else:
                type_name = type_table_by_file.get(rc.get("source_file", ""), {}).get(receiver)
        if not type_name:
            continue
        # A builtin global receiver type (Date, Promise, Map, ...) must not resolve
        # to a user symbol. _key() casefolds, so `x: Date; x.getTime()` would bind
        # the caller to a same-named user `class DATE` in another file, inventing
        # phantom `references[call]` edges and a false god node (#1726). The
        # cross-file CALL resolver already skips these globals; do the same here.
        if type_name in _LANGUAGE_BUILTIN_GLOBALS:
            continue
        type_defs = type_def_nids.get(_key(type_name), [])
        if not type_defs:
            # Table-typed only: an uppercase receiver also matches namespace aliases and
            # default imports, and node_modules is unscanned, so those are npm names.
            # The caller's family stands in for the `lang` tag TS raw_calls do not carry.
            if (property_receiver is None and not type_qualified
                    and _lang_family(rc.get("source_file")) == "jsts"):
                _park_unresolved_member_call(
                    node_by_id.get(caller), callee, type_name, "typescript", rc,
                )
            continue
        # Origin gate (#2553): the caller's file must actually see the matched
        # type — same file, a named import of the type, or a module import of
        # the type's file. Otherwise a third-party type name that happens to
        # collide with a local class fabricates an edge; emit nothing.
        # The same gate also picks among same-named definitions: `Context` can be
        # a class in one file and an interface in two others, and the caller's
        # import says which one its `c: Context` means. Exactly one visible
        # definition is required; none or several still emit nothing.
        # An inherited field's type is judged from the file declaring the field:
        # `class Child extends Base` need not import what `Base` holds.
        caller_file = file_of_node.get(declaring_nid or caller)
        imported = imported_by_filenode.get(caller_file, set())

        def _visible(nid: str) -> bool:
            type_file = file_of_node.get(nid)
            return (
                (caller_file is not None and caller_file == type_file)
                or nid in imported
                or (type_file is not None and type_file in imported)
            )

        if property_receiver is not None:
            # Nested functions have a `contains` edge from their lexical
            # owner. Imports belong to the outermost file node.
            enclosing: set[str] = set()
            while caller_file in file_of_node and caller_file not in enclosing:
                enclosing.add(caller_file)
                caller_file = file_of_node[caller_file]
            if caller_file is None:
                continue
            visible = [nid for nid in type_defs if node_by_id[nid].get("label") == type_name and (
                nid in symbol_imports_by_filenode.get(caller_file, ()) if property_type_imported
                else file_of_node.get(nid) == caller_file
            )]
        else:
            visible = [nid for nid in type_defs if _visible(nid)]
        if len(visible) != 1:
            continue
        type_nid = visible[0]
        method_nid = method_exact.get((type_nid, str(callee)))
        exact = method_nid is not None
        if (property_receiver is None and not exact
                and (type_nid, _key(callee)) not in method_key_ambiguous):
            method_nid = method_index.get((type_nid, _key(callee)))
        if not method_nid:
            # Receiver typed, but the type has no such method. The old fallback
            # (a `references` edge to the type node) was another fabrication
            # vector; skip instead, matching the C# resolver.
            continue
        # `foo` and `#foo` share a node labeled after the first one declared. A
        # public `c.foo()` reaches a `#foo`-labeled node only when the class also
        # declares a public `foo` (the node is marked); otherwise its `foo` comes
        # from elsewhere and the private method is not the target.
        method_node = node_by_id.get(method_nid, {})
        if type_qualified and (method_node.get("metadata") or {}).get("kind") == "type_alias_method":
            continue
        if (not exact and str(method_node.get("label", "")).lstrip(".").startswith("#")
                and not str(callee).startswith("#")
                and not method_node.get("_ts_public_twin")):
            continue
        if method_nid == caller or (caller, method_nid) in existing_pairs:
            continue
        existing_pairs.add((caller, method_nid))
        # `Type.method()` names the receiver type explicitly in source —
        # EXTRACTED; a receiver typed via the constructor-injection/local table
        # is inference — INFERRED (the Swift/C#/Java ternary).
        all_edges.append({
            "source": caller,
            "target": method_nid,
            "relation": "calls",
            "context": "call",
            "confidence": "EXTRACTED" if type_qualified else "INFERRED",
            "confidence_score": 1.0 if type_qualified else 0.85,
            "source_file": rc.get("source_file", ""),
            "source_location": rc.get("source_location"),
            "weight": 1.0,
        })


def _check_tree_sitter_version() -> None:
    """Raise a clear error if tree-sitter is too old for the new Language API."""
    try:
        from tree_sitter import LANGUAGE_VERSION
    except ImportError:
        raise ImportError(
            "tree-sitter is not installed. Run: pip install 'tree-sitter>=0.23.0'"
        )
    # Language API v2 starts at LANGUAGE_VERSION 14
    if LANGUAGE_VERSION < 14:
        import tree_sitter as _ts
        raise RuntimeError(
            f"tree-sitter {getattr(_ts, '__version__', 'unknown')} is too old. "
            f"graphify requires tree-sitter >= 0.23.0 (Language API v2). "
            f"Run: pip install --upgrade tree-sitter"
        )


_DISPATCH: dict[str, Any] = {
    ".py": extract_python,
    ".js": extract_js,
    ".jsx": extract_js,
    ".mjs": extract_js,
    ".cjs": extract_js,
    ".ts": extract_js,
    ".tsx": extract_js,
    ".mts": extract_js,
    ".cts": extract_js,
}


def _safe_extract_with_xaml_root(extractor, path: Path, root: Path) -> dict:
    # Publish the in-flight scan root on extractors.base (the correct import
    # direction) so root-dependent extractors — Markdown link resolution, the
    # XAML C# project clamp — can read it without reaching back into this module
    # (#3666). Despite the XAML-era name this wraps every extractor.
    previous_root = set_active_scan_root(root.resolve())
    try:
        return _safe_extract(extractor, path, scan_root=root)
    finally:
        set_active_scan_root(previous_root)
