# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extract.py :: extract() (L12528-14754), _extract_sequential, _get_extractor
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Lifted and trimmed: cache, ProcessPoolExecutor, warnings, Terraform/C++/incremental-corpus handling and non-wave language passes removed.
# LOCAL CHANGE (Phase 5): extract() also returns "unresolved_calls" (raw calls that never became an edge,
#   with reason/candidates) instead of discarding them. Marked "LOCAL CHANGE (Phase 5)" below. Upstream
#   nodes/edges output is unchanged (tests/test_vendor_golden.py).
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path, PurePath
from typing import Any
from .resolver_registry import LanguageResolver, run_language_resolvers
from .rcfile import effective_suffix
from .base import _LANGUAGE_BUILTIN_GLOBALS, _PYTHON_BUILTIN_NAMES, _make_id
from .ids import _file_stem
from .paths import disambiguate_ambiguous_candidates
from .models import _WORKSPACE_PACKAGE_CACHE
from .resolution import _PACKAGE_IMPORTS_CACHE, _SCAN_ROOT_NAMESPACE_CACHE, _TSCONFIG_ALIAS_CACHE, _TSCONFIG_BASEURL_CACHE, _augment_symbol_resolution_edges, _cached_realpath, _cached_source_key, _disambiguate_colliding_node_ids, _js_source_path, _resolve_cross_file_imports
from .objc import _objc_category_base_stem
from .extract import UNRESOLVED_CALLS_KEY, _DISPATCH, _JS_TS_SUFFIXES, _check_tree_sitter_version, _file_node_id, _lang_family, _lang_is_case_insensitive, _python_absolute_import_alias_files, _raise_recursion_limit, _repoint_python_package_imports, _repoint_python_sibling_imports, _repoint_python_sys_path_imports, _resolve_python_member_calls, _resolve_typescript_member_calls, _rewire_unique_stub_nodes, _safe_extract_with_xaml_root, _stamp_python_fixture_paths, _suppress_ambiguous_python_imports


def _get_extractor(path: Path) -> Any | None:
    """Return the extractor function for a file, or None if unsupported.

    Wave A ships Python and JS/TS/TSX only (see ``_DISPATCH`` in extract.py).
    """
    suffix = effective_suffix(path)
    if suffix not in _DISPATCH and suffix.lower() in _DISPATCH:
        suffix = suffix.lower()
    return _DISPATCH.get(suffix)


def _extract_sequential(
    work: list[tuple[int, Path]],
    per_file: list[dict | None],
    root: Path,
) -> None:
    """Extract files one by one (no cache, no process pool)."""
    for idx, path in work:
        extractor = _get_extractor(path)
        if extractor is None:
            per_file[idx] = {"nodes": [], "edges": []}
            continue
        per_file[idx] = _safe_extract_with_xaml_root(extractor, path, root)


# Cross-file, language-specific member-call resolvers that run after the shared
# direct-call pass (registry in resolver_registry.py). Upstream registers these
# in extract.py at import time; order is preserved: Python, then JS/TS.
_LANGUAGE_RESOLVERS = [
    LanguageResolver("python_member_calls", frozenset({".py"}), _resolve_python_member_calls),
    LanguageResolver(
        "typescript_member_calls", frozenset(_JS_TS_SUFFIXES), _resolve_typescript_member_calls
    ),
]


def extract(paths: list[Path], *, root: Path | None = None) -> dict:
    """Extract AST nodes and edges from a list of Python / JS / TS / TSX files.

    Vendored, trimmed form of ``graphify.extract.extract`` (wave A). Output is
    Graphify's: ``{"nodes", "edges", "input_tokens", "output_tokens",
    "failed_sources", "skipped_sources", "extracted_sources"}``.

    Two-pass process:
    1. Per-file structural extraction (classes, functions, imports)
    2. Cross-file resolution: import -> symbol edges, id disambiguation,
       receiver-typed member calls, and the shared direct-call pass.

    Args:
        paths: files to extract from.
        root: explicit anchor for source_file relativization, node ids, and
            symbol resolution (the scan root). Falls back to the common path
            prefix of ``paths``.
    """
    paths = [Path(p) for p in paths]
    anchor_root = Path(root) if root is not None else None
    _check_tree_sitter_version()
    _raise_recursion_limit()
    # Workspace package manifests/globs can change during watch or repeated extraction.
    _WORKSPACE_PACKAGE_CACHE.clear()
    # tsconfig/jsconfig compilerOptions are the same kind of state: keyed by
    # config path with no mtime component, so an edit to `paths` or `baseUrl`
    # was never observed again for the life of the process. `graphify watch`
    # and the MCP server both call extract() repeatedly in one process, so
    # every rebuild after the edit kept resolving through the stale alias map.
    # Clearing per run, not per file, leaves within-run caching intact.
    _TSCONFIG_ALIAS_CACHE.clear()
    _TSCONFIG_BASEURL_CACHE.clear()
    _PACKAGE_IMPORTS_CACHE.clear()
    _SCAN_ROOT_NAMESPACE_CACHE.clear()
    # Path-resolution memoization (#3500) is keyed by path (plus the cwd for a
    # relative path) with no mtime component, so — like the alias caches above —
    # a symlink repoint or a path that starts/stops existing between rebuilds in
    # a long-lived `graphify watch` / MCP process would otherwise replay a stale
    # result. Clear per run.
    _cached_realpath.cache_clear()
    _cached_source_key.cache_clear()

    # Infer a common root for cache keys (use first diverging segment, not sum of all matches)
    try:
        if not paths:
            root = Path(".")
        elif len(paths) == 1:
            root = paths[0].parent
        else:
            min_parts = min(len(p.parts) for p in paths)
            common_len = 0
            for i in range(min_parts):
                if len({p.parts[i] for p in paths}) == 1:
                    common_len += 1
                else:
                    break
            root = Path(*paths[0].parts[:common_len]) if common_len else Path(".")
    except Exception:
        root = Path(".")
    # An explicit anchor wins. cache_root is only a fallback anchor: it happens to
    # equal the scan root for the no---out CLI path and for watch, but with --out it
    # is the OUTPUT dir, and letting it anchor made every scanned file "out-of-root"
    # -> _portable_out_of_root_sf() -> bare basename for the whole corpus (#1941).
    if anchor_root is not None:
        root = anchor_root
    root = root.resolve()
    python_scan_paths = list(paths)
    python_module_alias_files, scan_root_aliases = _python_absolute_import_alias_files(
        python_scan_paths, root
    )
    ambiguous_python_modules = {
        module_id
        for module_id, module_paths in python_module_alias_files.items()
        if len(module_paths) > 1 and module_id not in scan_root_aliases
    }
    total = len(paths)

    per_file: list[dict | None] = [None] * total
    work: list[tuple[int, Path]] = []
    for i, path in enumerate(paths):
        if _get_extractor(path) is None:
            per_file[i] = {"nodes": [], "edges": []}
            continue
        work.append((i, path))
    _extract_sequential(work, per_file, root)


    # Fill any remaining None slots. With the #2444/#2445 handling above this
    # is unreachable; the error marker keeps any regression loud (and out of
    # the caches/#1666 paths) instead of letting a dropped file masquerade as
    # a legitimately-empty one.
    for i in range(total):
        if per_file[i] is None:
            per_file[i] = {
                "nodes": [], "edges": [],
                "error": "internal: no extraction result produced",
            }

    # #2543: collect sources that must NOT be stamped as up-to-date in the
    # incremental manifest. Two cases:
    #   - extractor returned an error (missing optional extra, parse failure, …)
    #   - extractor exists but produced zero nodes (#1666 empty-source set)
    # The CLI drops these from the stamped file set and clears any prior
    # hashes so the next run retries them after the user installs the extra
    # (or the transient failure self-heals) without deleting graphify-out/.
    _failed_sources: list[str] = []
    _failed_seen: set[str] = set()
    # A file the extractor declined by design is stamped (not a failure) yet has
    # zero nodes in the graph, which is exactly the shape the #2543 heal re-queues
    # forever (#2879 fixed only the failed-source path). Record them so the
    # manifest can mark the emptiness intentional and the heal can leave them be.
    _skipped_sources: list[str] = []
    _skipped_seen: set[str] = set()
    for i, _p in enumerate(paths):
        _res = per_file[i] or {}
        _key = str(_p)
        if _res.get("error"):
            if _key not in _failed_seen:
                _failed_sources.append(_key)
                _failed_seen.add(_key)
            # Do not let a failed producer's partial payload overwrite saved
            # definitions later when the successful files are merged.
            per_file[i] = {"nodes": [], "edges": [], "error": _res["error"]}
            continue
        if _res.get("skipped"):
            # The extractor declined this file by design (data JSON, #1224), so
            # zero nodes is the intended outcome rather than a failure. Marking
            # it failed keeps it out of the incremental manifest and re-queues
            # it on every subsequent run, forever (#2879).
            if _key not in _skipped_seen:
                _skipped_sources.append(_key)
                _skipped_seen.add(_key)
            continue
        if (not _res.get("nodes")) and _get_extractor(_p) is not None:
            if _key not in _failed_seen:
                _failed_sources.append(_key)
                _failed_seen.add(_key)

    all_nodes: list[dict] = []
    all_edges: list[dict] = []
    all_raw_calls: list[dict] = []
    for result in per_file:
        all_nodes.extend(result.get("nodes", []))
        all_edges.extend(result.get("edges", []))
        all_raw_calls.extend(result.get("raw_calls", []))
    # Function / method / class def ids for the cross-file indirect_call callable
    # guard. Built from the `_callable` node marker AFTER the id-remap / disambiguation
    # passes below (which rewrite node ids), so it can never go stale — see the
    # marker set in the per-file extractor. Populated just before the pass that uses it.
    callable_nids: set[str] = set()

    _suppress_ambiguous_python_imports(
        all_edges, all_nodes, all_raw_calls, ambiguous_python_modules,
        python_module_alias_files, root,
    )
    _augment_symbol_resolution_edges(
        paths, all_nodes, all_edges, root,
        ambiguous_python_modules=ambiguous_python_modules,
        raw_calls=all_raw_calls,
    )

    # Remap file node IDs from absolute-path-derived to the canonical
    # {parent_dir}_{stem} spec form so (a) graph.json edge endpoints are stable
    # across machines (#502) and (b) AST file nodes match the IDs semantic
    # subagents generate (#1033). Resolve before relativizing so paths passed in
    # relative form still anchor to the (resolved) root.
    id_remap: dict[str, str] = {}
    # Input files that minted each old file-level id key (resolved paths) (#4449). A key
    # names its owner's file node; a symbol of ANOTHER file that merely spells the same
    # string (``const sql`` in x.mjs next to x.sql) must not follow it.
    id_owner: dict[str, set[Path]] = {}
    # A target OUTSIDE the scan root (an out-of-root ProjectReference/.sln/bash
    # `source`/#include/relative import) can't be made relative to root; leaving
    # it absolute leaked the scan path including the OS username into a
    # committed graph.json (#1899). Fall back to a walk-up relative form, or the
    # bare basename when that would still embed foreign path segments (a
    # far-away or cross-drive target). Shared below by both the target_file
    # remap loop (edges with no node of their own, #2243) and the node-level
    # relativization pass further down (#1899/#2195).
    def _portable_out_of_root_sf(p: Path) -> str:
        try:
            rel = os.path.relpath(str(p), str(root)).replace("\\", "/")
        except ValueError:
            return p.name  # different Windows drive: no relative path exists
        updepth = 0
        for seg in rel.split("/"):
            if seg == "..":
                updepth += 1
            else:
                break
        # More than a couple of walk-ups means the target lives well outside the
        # corpus; its ancestor dirs would embed foreign (possibly user-named)
        # segments, so collapse to the basename.
        return p.name if updepth > 3 else rel

    # Symbol node IDs embed the file stem as a prefix (_file_node_id of the path
    # the extractor saw). For a root-level file that stem picks up the absolute
    # parent directory name, so a symbol becomes <rootdir>_main_run while the
    # file node is correctly relativized to main and the skill.md spec wants
    # main_run -- splitting the symbol into AST/semantic ghosts (#1096). Relativize
    # the symbol prefix the same way, gated by source_file so two files sharing a
    # prefix can't cross-contaminate. Keyed by resolved path -> (old_pref, new_pref).
    # Each file maps from up to TWO old prefixes — the input-form prefix
    # _file_node_id(path) and the absolute-resolved-form prefix
    # _file_node_id(path.resolve()). Alias/workspace imports resolve specifiers
    # through .resolve(), so their edge targets are keyed off the ABSOLUTE form;
    # when inputs are relative the two forms differ and absolute-derived targets
    # would otherwise orphan (#1529). Stored as a list so the symbol-prefix remap
    # below can try both (identical forms collapse to one — a no-op).
    prefix_remap: dict[Path, list[tuple[str, str]]] = {}
    # Canonical stem plus every prefix form a file's symbol ids may appear
    # under, keyed by resolved path — consumed by the target_file-guided
    # barrel repoint below (#1983). Unlike prefix_remap this records ALL
    # in-root files, not just those whose prefix changed.
    stem_forms: dict[Path, tuple[str, list[str]]] = {}
    # Canonicalize edge-target files too, not just this batch's inputs (#2169).
    # On an incremental run `paths` is only the CHANGED files, so a changed
    # file's cross-file import/re-export edges keep absolute-path-derived
    # target ids the remap below never learns — they match no node in the
    # merged graph and silently dangle. The target_file stamp (set at edge
    # emit time) names each resolved target, so registering id_remap /
    # stem_forms for those in-root files as well lets the edge remap and the
    # target_file-guided repoint pass fix them exactly as on a full scan.
    remap_paths: list[Path] = list(paths)
    # The remap below resolves the same few hundred file paths once per input,
    # once per stamped edge and once per node (tens of thousands of calls on a
    # mid-size repo). Resolve each distinct path once; a hit returns the same
    # Path the call would, and a path that raises is never stored.
    _resolve_memo: dict[str, Path] = {}

    def _resolved(p: "str | Path") -> Path:
        key = str(p)
        hit = _resolve_memo.get(key)
        if hit is None:
            hit = Path(p).resolve()
            _resolve_memo[key] = hit
        return hit

    _remap_seen: set[Path] = set()
    for _p in paths:
        try:
            _remap_seen.add(_resolved(_p))
        except (OSError, RuntimeError):
            pass
    for _e in all_edges:
        _tf = _e.get("target_file")
        if not _tf:
            continue
        _raw_tp = Path(_tf)
        try:
            _tp = _resolved(_raw_tp)
        except (OSError, RuntimeError):
            continue
        if _tp in _remap_seen:
            # Already covered: either the target is in this batch (its input
            # form is the same form the extractors minted ids from, and the
            # per-path loop registers both that and the resolved form) or an
            # earlier stamped edge registered it. Re-appending it here would
            # re-run its per-path iteration AFTER later batch files and could
            # flip the last-writer of a colliding old-id key.
            continue
        _remap_seen.add(_tp)
        try:
            _tp.relative_to(root)
        except ValueError:
            # Out-of-root target: `_file_node_id` (used below for in-root
            # targets) needs a root-relative path, so it cannot help here.
            # No node stands for this target either (target_file-stamped
            # edges intentionally mint no stub node, #2195), so unlike an
            # out-of-root node the belt-and-braces pass below never learns
            # this id from anywhere — without registering it here the raw
            # scan-path slug survives in the edge forever (#2243). Give it
            # the same portable "ext_" id an out-of-root node would get; a
            # target that does not actually exist on disk stays dangling,
            # exactly as before.
            try:
                if _tp.is_file():
                    ext_new_id = _make_id("ext", _portable_out_of_root_sf(_tp))
                    id_remap[_make_id(str(_tp))] = ext_new_id
                    if _raw_tp != _tp:
                        id_remap[_make_id(str(_raw_tp))] = ext_new_id
                    # Bash entrypoint endpoints suffix the file-level id with
                    # "__entry" (script-invocation `calls` edges,
                    # extractors/bash.py); register the suffixed forms too so
                    # an out-of-root invoked script canonicalizes instead of
                    # keeping the absolute scan-path slug (#2243).
                    id_remap.setdefault(
                        _make_id(str(_tp)) + "__entry", ext_new_id + "__entry")
                    if _raw_tp != _tp:
                        id_remap.setdefault(
                            _make_id(str(_raw_tp)) + "__entry",
                            ext_new_id + "__entry")
            except OSError:
                pass
            continue
        try:
            if not _tp.is_file():
                # Speculatively-resolved target that doesn't exist (e.g. an
                # import of a not-yet-created sibling): keep its raw id
                # dangling, exactly as before, so no false canonical edge is
                # fabricated toward a nonexistent file.
                continue
        except OSError:
            continue
        remap_paths.append(_tp)
        # Also register the AS-STAMPED (unresolved) form. The edge target id
        # was minted from the stamped path exactly as written (e.g.
        # ``str(base / rel)`` for a Python relative import), which under a
        # symlinked root (macOS /tmp -> /private/tmp) or relative inputs
        # differs from the resolved form; the per-path loop below derives the
        # old ids from whichever Path it is given, so a missing form would
        # leave the edge target unmapped and dangling.
        if _raw_tp != _tp:
            _remap_seen.add(_raw_tp)
            remap_paths.append(_raw_tp)
    # Nodes this batch emits for a file that is NOT in it, such as the
    # code-behind class a XAML file embeds from Foo.xaml.cs. In a full scan the
    # other file is in `paths` and the loop below canonicalizes that node's
    # scan-path id. On an incremental run that edits only Foo.xaml it was never
    # registered, so the absolute path leaked into the persisted id.
    for _n in all_nodes:
        _sf = _n.get("source_file")
        if not _sf or not isinstance(_sf, str):
            continue
        _raw_sp = Path(_sf)
        try:
            _sp = _resolved(_raw_sp)
        except (OSError, RuntimeError):
            continue
        if _sp in _remap_seen:
            continue
        _remap_seen.add(_sp)
        try:
            _sp.relative_to(root)
            if not _sp.is_file():
                continue
        except (ValueError, OSError):
            continue
        remap_paths.append(_sp)
        if _raw_sp != _sp:
            _remap_seen.add(_raw_sp)
            remap_paths.append(_raw_sp)
    for path in remap_paths:
        old_id = _make_id(str(path))
        try:
            rel = path.relative_to(root)
        except ValueError:
            try:
                rel = _resolved(path).relative_to(root)
            except ValueError:
                continue
        new_id = _file_node_id(rel)
        if old_id != new_id:
            id_remap[old_id] = new_id
            id_owner.setdefault(old_id, set()).add(_resolved(path))
        # Also register the absolute-resolved form of the file-level id so
        # alias/workspace import targets (resolved via .resolve()) remap to
        # canonical instead of orphaning (#1529).
        path_abs = _resolved(path)
        old_id_abs = _make_id(str(path_abs))
        if old_id_abs != new_id:
            id_remap[old_id_abs] = new_id
            id_owner.setdefault(old_id_abs, set()).add(path_abs)
        old_prefs: list[tuple[str, str]] = []
        old_pref = _file_node_id(path)
        if old_pref != new_id:
            old_prefs.append((old_pref, new_id))
        old_pref_abs = _file_node_id(path_abs)
        if old_pref_abs != new_id and old_pref_abs != old_pref:
            old_prefs.append((old_pref_abs, new_id))
        # An ObjC category (`Foo+Cat.h`) keys its class node and methods off the
        # BASE stem `Foo`, so they fold into `Foo.h`'s class (#1556). Those ids
        # start with the base stem's prefix, not this file's, so register it as
        # well, after the file's own prefixes, or they keep the absolute-path form
        # and the checkout location leaks into the graph (#502).
        if "+" in rel.name:
            rel_stem = _file_stem(rel)
            base_rel = _objc_category_base_stem(rel_stem)
            if base_rel != rel_stem:
                new_base = _make_id(base_rel)
                for _form in (path, path_abs):
                    old_base = _make_id(_objc_category_base_stem(_file_stem(_form)))
                    if old_base != new_base and (old_base, new_base) not in old_prefs:
                        old_prefs.append((old_base, new_base))
        # Bash entrypoint node ids append "__entry" to the file-level id
        # (extractors/bash.py), so a script-invocation edge endpoint minted
        # from an out-of-batch target path keeps a suffixed absolute-derived
        # id neither the plain id_remap key above nor the source_file-gated
        # prefix pass below (nodes only) can reach on an incremental run
        # (#2243). Register the suffixed forms, preserving the extension tail
        # exactly as the prefix remap yields for in-batch entry nodes
        # (`c.sh` -> `c_sh__entry`): new prefix + the tail of the minted id.
        for _old, _pref in ((old_id, old_pref), (old_id_abs, old_pref_abs)):
            if not _old.startswith(_pref):
                continue
            _entry_new = new_id + _old[len(_pref):] + "__entry"
            _entry_old = _old + "__entry"
            if _entry_old != _entry_new:
                id_remap.setdefault(_entry_old, _entry_new)
        if old_prefs:
            prefix_remap[path_abs] = old_prefs
        # Absolute form first: it is the longest, so prefix decomposition can
        # try forms in order without a shorter form shadowing it.
        stem_forms[path_abs] = (
            new_id, [old_pref_abs, old_pref, new_id]
        )
    # A key is contested when a node of a different file carries it as one of that
    # file's OWN symbol ids (id starts with a stem prefix of its file). ``held`` lists
    # the files that carry such a node. Every other key renames exactly as before
    # (#1529, #2169, #2243) (#4449).
    contested: set[str] = set()
    held: dict[str, set[Path]] = {}
    for _n in all_nodes:
        _k, _sf = _n.get("id"), _n.get("source_file")
        if _k in id_remap and _k in id_owner and _sf and _resolved(_sf) not in id_owner[_k]:
            _forms = stem_forms.get(_resolved(_sf))
            if _forms and any(_k.startswith(_f + "_") for _f in _forms[1]):
                contested.add(_k)
                held.setdefault(_k, set()).add(_resolved(_sf))

    def _remapped(nid, owner_sf):
        """id_remap[nid], or None to keep nid. A contested key stays on an item whose
        file holds its own node with that id and did not mint the key; everything else
        (the owner's file, or a file that only REFERS to the owner) renames as before."""
        new = id_remap.get(nid)
        if new is None or nid not in contested:
            return new
        try:
            if not owner_sf:
                return new
            f = _resolved(owner_sf)
            if f in id_owner[nid]:
                return new
            return None if f in held[nid] else new
        except (OSError, RuntimeError):
            return new

    if id_remap:
        for n in all_nodes:
            _new = _remapped(n.get("id"), n.get("source_file"))
            if _new is not None:
                n["id"] = _new
        for e in all_edges:
            _sf = e.get("source_file")
            _new = _remapped(e.get("source"), _sf)
            if _new is not None:
                e["source"] = _new
            _new = _remapped(e.get("target"), e.get("target_file") or _sf)
            if _new is not None:
                e["target"] = _new
        # raw_calls carry caller_nid, consumed by the cross-file call pass far
        # below (after this remap). A module-TOP-LEVEL indirect_call/callback
        # records the FILE-level id as its caller — the id minted from the
        # absolute input path that this very remap just rewrote on the file
        # node. Without rewriting the raw_calls too, the emitted
        # indirect_call edge keeps the machine-specific absolute-derived
        # source and matches no node in the graph (#2231). Mirrors the
        # sym_remap raw_calls rewrite in the prefix pass below.
        for rc in all_raw_calls:
            _new = _remapped(rc.get("caller_nid"), rc.get("source_file"))
            if _new is not None:
                rc["caller_nid"] = _new
            if rc.get("evidence_owner"):
                _new_eo = _remapped(rc.get("evidence_owner"), rc.get("source_file"))
                if _new_eo is not None:
                    rc["evidence_owner"] = _new_eo
    if prefix_remap:
        sym_remap: dict[str, str] = {}
        edge_alias_candidates: dict[str, set[str]] = {}
        for n in all_nodes:
            sf = n.get("source_file")
            if not sf:
                continue
            # Package nodes carry a canonical name-keyed id (pkg_<name>) that must
            # stay identical across every manifest that references the package, so
            # they are exempt from the file-stem prefix remap (#1377), like the
            # type=module anchors (#1327).
            if n.get("type") == "package":
                continue
            try:
                entry = prefix_remap.get(_resolved(sf))
            except Exception:
                continue
            if entry is None:
                continue
            nid = n.get("id", "")
            # Try both the input-form and absolute-form prefixes for this file
            # (#1529). source_file gating above already prevents cross-file
            # contamination, so the first matching prefix wins.
            canonical_nid: str | None = None
            for old_pref, new_pref in entry:
                if nid.startswith(old_pref + "_"):
                    canonical_nid = new_pref + nid[len(old_pref):]
                    if canonical_nid != nid:
                        sym_remap[nid] = canonical_nid
                    break
                if nid.startswith(new_pref + "_"):
                    canonical_nid = nid
                    break
            if canonical_nid is None:
                continue
            # Named alias imports/re-exports can retain an absolute-prefixed target
            # when the symbol node is already canonical. Record every old form
            # so a redundant import edge or dangling re-export target can be fixed
            # without globally reinterpreting an id that another real node may own.
            for old_pref, new_pref in entry:
                if not canonical_nid.startswith(new_pref + "_"):
                    continue
                old_nid = old_pref + canonical_nid[len(new_pref):]
                if old_nid != canonical_nid:
                    edge_alias_candidates.setdefault(old_nid, set()).add(canonical_nid)
        if sym_remap:
            for n in all_nodes:
                if n.get("id") in sym_remap:
                    n["id"] = sym_remap[n["id"]]
            for e in all_edges:
                if e.get("source") in sym_remap:
                    e["source"] = sym_remap[e["source"]]
                if e.get("target") in sym_remap:
                    e["target"] = sym_remap[e["target"]]
            # raw_calls carry caller_nid (a symbol id) consumed by the cross-file
            # call pass below, after this remap — rewrite it too or those edges
            # would dangle on their (stale) source.
            for rc in all_raw_calls:
                cn = rc.get("caller_nid")
                if cn in sym_remap:
                    rc["caller_nid"] = sym_remap[cn]
                eo = rc.get("evidence_owner")
                if eo in sym_remap:
                    rc["evidence_owner"] = sym_remap[eo]
        if edge_alias_candidates:
            def _edge_key(edge: dict) -> bytes:
                # target_file is a transient stamp (#1814/#1983); exclude it
                # from twin identity or an alias edge (stamped) never matches
                # the canonical twin the shared resolver emits (unstamped).
                # A digest, since one key per edge in the corpus is kept at once.
                return hashlib.blake2b(json.dumps(
                    {k: v for k, v in edge.items() if k != "target_file"},
                    sort_keys=True, separators=(",", ":"), default=str,
                ).encode(), digest_size=16).digest()
            edge_key_counts = Counter(_edge_key(edge) for edge in all_edges)
            owned_node_ids = {node.get("id") for node in all_nodes}
            deduped_edges: list[dict] = []
            for edge in all_edges:
                if edge.get("relation") == "re_exports":
                    candidates = edge_alias_candidates.get(edge.get("target", ""), set())
                    if len(candidates) == 1 and edge.get("target") not in owned_node_ids:
                        edge["target"] = next(iter(candidates))
                    deduped_edges.append(edge)
                    continue
                candidates = (
                    edge_alias_candidates.get(edge.get("target", ""), set())
                    if edge.get("relation") == "imports"
                    else set()
                )
                if len(candidates) == 1:
                    candidate = next(iter(candidates))
                    twin_key = _edge_key({**edge, "target": candidate})
                    # Drop only when the shared resolver emitted the exact
                    # canonical twin. Otherwise the target may be a legitimate
                    # owned node id.
                    if edge_key_counts[twin_key]:
                        if edge.get("target") in owned_node_ids:
                            edge_key_counts[twin_key] -= 1
                        continue
                deduped_edges.append(edge)
            all_edges[:] = deduped_edges
            del edge_key_counts, owned_node_ids, deduped_edges, edge_alias_candidates

    # Repoint symbol-level alias edges that resolve THROUGH a barrel (#1983
    # follow-up). The candidates rewrite above learns old→canonical forms only
    # from symbols a file DEFINES; a barrel defines nothing, so a re-export or
    # named import that resolves to one keeps an absolute-prefixed, dangling
    # target no rewrite ever learns. Use the target_file stamp to decompose
    # such a target into (canonical file stem, symbol), follow the barrel's own
    # already-canonical re_exports edge to the defining symbol — iterating so
    # multi-hop barrel chains resolve one hop per pass — and, when no chain
    # leads to a real node, canonicalize the prefix anyway so a checkout path
    # never survives in an edge target.
    if stem_forms:
        owned_ids = {n.get("id") for n in all_nodes}

        def _decompose(target: str, tf: str) -> "tuple[str, str] | None":
            try:
                forms = stem_forms.get(_resolved(tf))
            except (OSError, RuntimeError):
                return None
            if not forms:
                return None
            canonical, prefixes = forms
            for pref in prefixes:
                if pref and target.startswith(pref + "_"):
                    return canonical, target[len(pref) + 1:]
            return None

        # (canonical file id, symbol) → set of owned targets, learned from
        # symbol-level re_exports edges that already point at a real node. A set
        # (not last-write-wins): when a barrel re-exports the SAME local name
        # from two different modules (`export {x} from './a'; export {x as y}
        # from './b'` — both key on local name `x`), the key becomes ambiguous
        # and must NOT be guessed, or we fabricate a wrong edge. Ambiguous keys
        # resolve to None so the edge falls to the dangling-canonical fallback
        # (dropped at build), while the shared resolver's correct edge survives.
        chain: dict[tuple[str, str], set] = {}

        def _resolve1(key) -> "str | None":
            targets = chain.get(key)
            return next(iter(targets)) if targets and len(targets) == 1 else None

        def _learn(e: dict) -> None:
            tf = e.get("target_file")
            if not tf or e.get("target") not in owned_ids:
                return
            dec = _decompose(e.get("target", ""), tf)
            if dec is not None:
                chain.setdefault((e.get("source"), dec[1]), set()).add(e["target"])

        for e in all_edges:
            if e.get("relation") == "re_exports":
                _learn(e)

        pending = [
            e for e in all_edges
            if e.get("relation") in ("re_exports", "imports")
            and e.get("target_file")
            and e.get("target") not in owned_ids
        ]
        for _ in range(8):  # bounded: each pass resolves one barrel hop
            progressed = False
            still: list[dict] = []
            for e in pending:
                dec = _decompose(e.get("target", ""), e["target_file"])
                resolved_target = _resolve1((dec[0], dec[1])) if dec else None
                if resolved_target is None:
                    still.append(e)
                    continue
                e["target"] = resolved_target
                if e.get("relation") == "re_exports":
                    # This barrel's edge now feeds the next hop. Learn it
                    # directly — decomposing the repointed target against this
                    # edge's own target_file would fail, since the target now
                    # carries the DEFINING file's stem, not the barrel's.
                    chain.setdefault((e.get("source"), dec[1]), set()).add(resolved_target)
                progressed = True
            pending = still
            if not progressed:
                break
        for e in pending:
            dec = _decompose(e.get("target", ""), e["target_file"])
            if dec is not None:
                e["target"] = f"{dec[0]}_{dec[1]}"

    # Repoint Python absolute imports onto the real file nodes under a nested
    # (src/) package root before the resolver/import-evidence passes run, so the
    # graph is identical regardless of scan root (#2072).
    _repoint_python_package_imports(paths, all_nodes, all_edges, root)
    _repoint_python_sibling_imports(paths, all_nodes, all_edges, root)
    _repoint_python_sys_path_imports(per_file, all_nodes, all_edges, root)
    # Salt colliding ids apart BEFORE the C# partial merge. The merge rewires the
    # edges of every half onto the canonical half's id; if that id collides with
    # another file's node (`Spec.cs` next to `_Spec.cs`, `Cfg/Helpers.cs` next to
    # `Cfg_Helpers.cs`), the disambiguation would look those rewired edges up by
    # their own source_file, i.e. the file of the half they came from, not of the
    # canonical half; it would miss and leave them on a dead id. Run first, it
    # splits only genuinely distinct nodes; the merge then joins the halves by
    # type path, whatever their (salted) ids.
    _disambiguate_colliding_node_ids(all_nodes, all_edges, all_raw_calls, root)
    # Cross-file Python import resolution and type-reference repointing (#3252)
    py_paths = [p for p in paths if effective_suffix(p) == ".py"]
    if py_paths:
        py_results = [r for r, p in zip(per_file, paths) if effective_suffix(p) == ".py"]
        try:
            cross_file_edges = _resolve_cross_file_imports(
                py_results, py_paths, all_nodes, all_edges,
                ambiguous_python_modules=ambiguous_python_modules,
            )
            all_edges.extend(cross_file_edges)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("Cross-file import resolution failed, skipping: %s", exc)
    _rewire_view = list(all_nodes)
    _rewire_unique_stub_nodes(_rewire_view, all_edges, root)
    _kept = {id(n) for n in _rewire_view}
    all_nodes[:] = [n for n in all_nodes if id(n) in _kept]

    # Cross-file call resolution for all languages
    # Each extractor saved unresolved calls in raw_calls. Now that we have all
    # nodes from all files, resolve any callee that exists in another file.
    # Build name → ALL matching node IDs so we can skip ambiguous common names
    # (e.g. "log", "execute", "find") that appear in multiple files — resolving
    # those inflates god_nodes ranking with spurious cross-file edges.
    # Build label -> node_id index for cross-file call resolution.
    # Skip rationale nodes (their labels are docstring text, not callable
    # identifiers, and they were polluting matches for short names — #563).
    global_label_to_nids: dict[str, list[str]] = {}      # exact-case (all languages)
    global_label_to_nids_ci: dict[str, list[str]] = {}   # case-INSENSITIVE-language nodes
    # #2406: on an incremental rebuild only the CHANGED files are parsed, so
    # `all_nodes` alone cannot see a callee that lives in an unchanged file and
    # every changed->unchanged DIRECT call silently vanished (while the file-level
    # `imports` edge survived, because the JS/Python symbol-resolution pass
    # reads the import TARGET off disk instead of off the node list). Extend the
    # resolution indexes — and ONLY the indexes — with the caller-supplied
    # unchanged-corpus nodes. Fresh nodes win on id collision, nothing is
    # appended to `all_nodes`, and raw_calls still come solely from `paths`, so
    # the emitted edges remain sourced by the re-extracted files.
    #
    # Scope: this list feeds the shared direct-call loop below, the
    # indirect_call callable guard (#2438, via the persisted `_callable` /
    # `_callable_class` markers), and — together with resolution_context_edges —
    # the member-call resolvers run by run_language_resolvers (#2437).
    resolution_nodes = all_nodes
    # Single fused pass over resolution_nodes building three indexes that were
    # formerly three independent full scans (global_label_to_nids[_ci],
    # callable_nids, class_nids). No node mutation happens between the original
    # scans, so one pass is behaviourally identical.
    #   - callable_nids: callable-def ids for the indirect_call callable guard,
    #     read from the `_callable` marker on the FINAL (post-remap) nodes — so a
    #     callback resolves only to a real function/method/class, never a
    #     same-named data symbol, and the guard never goes stale when node ids
    #     were relativized/disambiguated above (#1566). Read from
    #     `resolution_nodes`, not `all_nodes` (#2438): an unchanged callee's
    #     context node carries the marker persisted in graph.json, so an
    #     incremental rebuild keeps resolving callbacks into unchanged files
    #     while data symbols stay excluded.
    #   - class_nids: class defs are callable only via their constructor; they
    #     are frequently passed as descriptive values (`select(Model)`, exception
    #     tuples), not invoked. Excluded from the indirect_call guard below to
    #     avoid false edges (#2137).
    # The callable/class markers are read for EVERY node (no rationale/namespace
    # or C#-constructor skip), so they are collected before the label-index skips.
    callable_nids: set[str] = set()
    class_nids: set[str] = set()
    for n in resolution_nodes:
        if n.get("_callable"):
            callable_nids.add(n["id"])
        if n.get("_callable_class"):
            class_nids.add(n["id"])
        if n.get("file_type") == "rationale" or n.get("type") == "namespace":
            continue
        # TypeScript alias signatures require a typed receiver.
        if (n.get("metadata") or {}).get("kind") == "type_alias_method":
            continue
        raw = n.get("label", "")
        normalised = raw.strip("()").lstrip(".")
        if normalised:
            # Case is semantic in most languages, so index (and match, below) by exact
            # case — folding collapses `Path` (class) into `PATH` (env var) and makes a
            # single shell variable the #1 god-node (#1581). Only case-insensitive
            # languages (PHP/SQL/Nim) also get a folded key for legitimate fold-matching.
            global_label_to_nids.setdefault(normalised, []).append(n["id"])
            if _lang_is_case_insensitive(n.get("source_file")):
                global_label_to_nids_ci.setdefault(normalised.lower(), []).append(n["id"])

    # Build evidence index from import edges so cross-file calls backed by an
    # explicit import statement can be promoted from INFERRED to EXTRACTED.
    # Direct symbol imports (`import { foo }` / `const { foo } = require()`) are
    # the strongest evidence — caller's file_id has an `imports` edge directly to
    # the callee's symbol id. Module imports (`imports_from`) are weaker but still
    # confirm the caller pulled in the callee's source file.
    file_to_symbol_imports: dict[str, set[str]] = {}
    file_to_module_imports: dict[str, set[str]] = {}
    # Fused single pass over all_edges. Besides the import-evidence maps this also
    # builds `existing_pairs` and `call_like_pairs` (formerly two more full edge
    # scans further down). all_edges is not mutated between here and their former
    # build sites, so the fused maps are identical:
    #   - existing_pairs: every (source, target) edge, used (and extended) by the
    #     direct-call loop below as a dedup set.
    #   - call_like_pairs: call-like pairs only, for the indirect_call dedup — an
    #     `imports` edge from a file to the symbol it imports is EXPECTED and must
    #     not suppress an indirect_call to that same symbol (JS/TS named imports
    #     create such an edge).
    existing_pairs: set[tuple] = set()
    call_like_pairs: set[tuple] = set()
    for e in all_edges:
        rel = e.get("relation")
        existing_pairs.add((e["source"], e["target"]))
        if rel in ("calls", "indirect_call"):
            call_like_pairs.add((e["source"], e["target"]))
        if rel == "imports":
            file_to_symbol_imports.setdefault(e["source"], set()).add(e["target"])
        elif rel == "imports_from":
            file_to_module_imports.setdefault(e["source"], set()).add(e["target"])

    # Map each node back to its containing file node id so we can ask
    # "did the caller's file import the callee's file?"
    # A node and its file node share the exact same ``source_file`` string, and a
    # file node is the one whose label is the basename (``add_node(file_nid,
    # path.name)``). Resolving file membership by that shared string is robust
    # against the path-resolution/symlink mismatch that makes
    # ``relative_to(root.resolve())`` throw and fall back to a non-matching
    # absolute-derived id — which would spuriously fail import evidence and (with
    # the #1659 JS/TS gate below) drop a legitimately-imported call.
    sf_to_file_nid: dict[str, str] = {}
    for n in resolution_nodes:
        sf = n.get("source_file")
        if sf and n.get("label") == Path(str(sf)).name:
            sf_to_file_nid.setdefault(str(sf), n["id"])
    nid_to_file_nid: dict[str, str] = {}
    # nid -> raw source_file string, for the ambiguous-name tie-breakers below
    # (test/non-test classification + path proximity). Kept separate from the
    # file-node-id map because tie-breaking compares the actual file paths.
    nid_to_source_file: dict[str, str] = {}
    # nid -> label, so a resolved Rust call target can be told apart from a
    # constructor: a function/method node is labelled `name()` / `.name()`, a
    # data definition (struct/enum/trait) carries the bare name. A cross-file
    # `Foo(x)` onto a bare-name node constructs a value; it is not a function
    # call and must not count as one. Built in the SAME pass as the file-node
    # maps (formerly a separate full scan); unlike nid_to_source_file it covers
    # every id-bearing node, so it is set before the no-source_file skip.
    nid_to_label: dict[str, str] = {}
    for n in resolution_nodes:
        _nid = n.get("id")
        if _nid:
            nid_to_label[_nid] = str(n.get("label", ""))
        sf = n.get("source_file")
        if not sf:
            continue
        nid_to_source_file[n["id"]] = str(sf)
        fnid = sf_to_file_nid.get(str(sf))
        if fnid is not None:
            nid_to_file_nid[n["id"]] = fnid
            continue
        # Fallback (no file node found for this source_file): derive it the old
        # way from the relativized path.
        sf_path = Path(sf)
        try:
            sf_rel = sf_path.relative_to(root) if sf_path.is_absolute() else sf_path
        except ValueError:
            sf_rel = sf_path
        nid_to_file_nid[n["id"]] = _file_node_id(sf_rel)

    # existing_pairs, nid_to_label and call_like_pairs are built above in their
    # fused passes (edge pass and the file-node node pass).
    # JS/TS/JSX modules have no implicit cross-module scope: a call into another
    # file is real ONLY if the caller imported it. So a cross-file call from one
    # of these files with no import evidence is gated below (#1659).
    _JS_TS_CALL_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
    for rc in all_raw_calls:
        if rc.get("_ambiguous_python_import"):
            continue
        callee = rc.get("callee", "")
        if not callee:
            continue
        python_import_files: set[Path] | None = None
        if binding := rc.get("_python_import_binding"):
            callee, module_name, target_file = binding
            python_import_files = (
                {Path(target_file).resolve()} if target_file is not None
                else {Path(p) for p in python_module_alias_files.get(_make_id(module_name), ())}
            )
        if callee in _LANGUAGE_BUILTIN_GLOBALS:
            continue
        # Skip member-call callees: obj.log() → "log" has no import evidence
        # and collides with any top-level function named "log" in the corpus.
        if rc.get("is_member_call"):
            continue
        # Skip Ruby include/extend/prepend mixin markers: they carry a module
        # name as `callee` but are not calls — the Ruby resolver turns them into
        # `mixes_in` edges. Letting the shared pass emit a `calls` edge here would
        # both mislabel the relation and block the mixes_in emit as a dup (#1668).
        if rc.get("is_mixin"):
            continue
        # Exact-case match first (case is semantic). Fold only when the CALLING
        # file's language is case-insensitive, and only against the folded index of
        # case-insensitive-language definitions — so a Python `Path()` call can never
        # resolve to a shell `PATH` node (#1581).
        candidates = global_label_to_nids.get(callee, [])
        if not candidates and _lang_is_case_insensitive(rc.get("source_file")):
            candidates = global_label_to_nids_ci.get(callee.lower(), [])
        if python_import_files is not None:
            candidates = [
                candidate for candidate in candidates
                if _js_source_path(nid_to_source_file.get(candidate, ""), root) in python_import_files
            ]
        if not candidates:
            continue
        stub_scope_hit = False
        # Cross-language guard: never bind a call to a definition in a different
        # language family. Name-only matching was resolving a TSX callback passed
        # by name to a same-named Kotlin method in the Android half of the repo
        # (and a Python call to a Kotlin fun) — phantom edges the extraction spec
        # explicitly forbids. Candidates whose family is unknown (no source_file,
        # non-code nodes) are kept, preserving the previous permissive behavior;
        # real interop pairs (Kotlin↔Java, C↔C++↔ObjC, JS↔TS) share a family and
        # still resolve.
        caller_family = _lang_family(rc.get("source_file"))
        if caller_family is not None:
            candidates = [
                c for c in candidates
                if (candidate_family := _lang_family(nid_to_source_file.get(c))) is None
                or candidate_family == caller_family
            ]
            if not candidates:
                continue
        caller = rc["caller_nid"]
        # Resolve the caller's file via the raw_call's own source_file string,
        # which is stable regardless of any caller_nid remap. An indirect
        # callback's caller_nid is the file node, whose id may have been
        # relativized after the raw_call was recorded, so a caller_nid lookup can
        # miss and (with the #1659 gate) drop a legitimately-imported callback.
        caller_file_nid = (
            sf_to_file_nid.get(str(rc.get("source_file", "")))
            or nid_to_file_nid.get(caller)
        )
        imported_symbols = file_to_symbol_imports.get(caller_file_nid, set())
        imported_modules = file_to_module_imports.get(caller_file_nid, set())
        def _has_import_evidence(candidate_id: str) -> bool:
            # Direct symbol import (`import { foo }`) is the strongest evidence:
            # the caller's file has an `imports` edge straight to this symbol.
            # A module import (`import './helper.js'`) confirms the caller pulled
            # in the file the candidate lives in.
            candidate_file_nid = nid_to_file_nid.get(candidate_id)
            return (
                candidate_id in imported_symbols
                or (candidate_file_nid is not None and candidate_file_nid in imported_modules)
            )

        if len(candidates) == 1:
            tgt = candidates[0]
            has_import_evidence = _has_import_evidence(tgt)
        else:
            # Ambiguous name (defined in 2+ files). Don't bail outright (#1219):
            # if the caller has explicit import evidence pointing at exactly one
            # of the candidates, that named import disambiguates unambiguously.
            # Prefer direct symbol-import matches; fall back to module-import
            # matches only when they too collapse to a single target. Without a
            # unique evidence-backed pick we skip, preserving the #543 guard
            # against over-connecting common short names (log, execute, find).
            symbol_matches = [c for c in candidates if c in imported_symbols]
            if len(symbol_matches) == 1:
                tgt = symbol_matches[0]
                has_import_evidence = True
            else:
                module_matches = [
                    c for c in candidates
                    if (cf := nid_to_file_nid.get(c)) is not None and cf in imported_modules
                ]
                if len(module_matches) == 1:
                    tgt = module_matches[0]
                    # Module-level import evidence only proves the caller pulled in
                    # the callee's source file, not that it imported this specific
                    # symbol. Promoting to EXTRACTED here falsely certifies a
                    # same-named symbol that was never actually imported (#2945).
                    has_import_evidence = False
                else:
                    # No unique import evidence. Instead of dropping the edge
                    # outright (which let a single same-named test mock erase the
                    # real call graph, #1553), apply the shared god-node
                    # tie-breakers (non-test preference, then path proximity).
                    # Resolve only if exactly one candidate survives; otherwise
                    # the #543/#1219 guard still holds and we skip.
                    tgt = disambiguate_ambiguous_candidates(
                        candidates,
                        {c: nid_to_source_file.get(c, "") for c in candidates},
                        rc.get("source_file", ""),
                    )
                    if tgt is None:
                        # LOCAL CHANGE (Phase 5): record why, instead of dropping silently.
                        rc["_unresolved_reason"] = "ambiguous_name"
                        rc["_candidates"] = list(candidates)
                        continue
                    has_import_evidence = False
        # #4989: Python bare names resolve through the caller module's own
        # bindings. A builtin-named callee is only a project symbol when the
        # caller's file imports that exact symbol. Module-import evidence (the
        # caller imported some other name from the file defining a same-named
        # class) must NOT count: it used to promote `raise NotImplementedError`
        # to EXTRACTED against a package class the file never bound (#2945 is
        # the same distinction for confidence, this is the binding condition).
        # Without a direct import the name is the builtin, so prefer no edge.
        if (
            effective_suffix(str(rc.get("source_file", ""))) == ".py"
            and callee in _PYTHON_BUILTIN_NAMES
            and tgt not in imported_symbols
        ):
            continue
        # A source-less candidate is an unresolved external stub, not a
        # project-defined callable. It can remain a target of type/reference
        # edges, but a name-only call must not turn it into a cross-file calls
        # hub (#3156). Source-backed project definitions continue normally.
        if not nid_to_source_file.get(tgt):
            continue
        if rc.get("indirect"):
            # Cross-file indirect dispatch: a callback passed BY NAME
            # (`from .h import fn; pool.submit(fn)`, or listed in a dispatch
            # table). Resolved through the same single-definition / import-evidence
            # candidate logic as a direct call, but emitted as a distinct INFERRED
            # `indirect_call` and ONLY when the target is a real callable def —
            # never a same-named data symbol. Stays INFERRED even with import
            # evidence: the name is referenced as a value here, not invoked. Dedup
            # is call-aware (an existing direct `calls` edge pre-empts it; a benign
            # `imports` edge to the same symbol does NOT suppress it).
            if tgt != caller and (caller, tgt) not in call_like_pairs and tgt in callable_nids and tgt not in class_nids:
                call_like_pairs.add((caller, tgt))
                all_edges.append({
                    "source": caller,
                    "target": tgt,
                    "relation": "indirect_call",
                    "context": rc.get("context", "argument"),
                    "confidence": "INFERRED",
                    # 0.85, not 0.8: the rubric in references/extraction-spec.md
                    # is a discrete set {0.55, 0.65, 0.75, 0.85, 0.95} and 0.8 is
                    # not in it. Same tier, same meaning ("strong inference"),
                    # now a value the documented scale actually contains (#2813).
                    "confidence_score": 0.85,
                    "source_file": rc.get("source_file", ""),
                    "source_location": rc.get("source_location"),
                    "weight": 1.0,
                })
            continue
        # #1659: a JS/TS DIRECT call with no import evidence is almost always an
        # unrelated same-named export in a package that was never imported — a
        # phantom cross-package edge (a 14-package monorepo had `platform` and
        # `sidecar` shown as depending on `registry-protocol` purely because it
        # exported generically-named symbols). JS/TS modules have no implicit
        # cross-module scope, so leave it unresolved rather than binding by name
        # alone. Other languages keep the #1553 single-candidate resolution:
        # C/C++ headers, Ruby autoload, and same-package implicit scope
        # legitimately call across files without an explicit import. Scoped to
        # direct calls: the indirect_call path above is already conservative
        # (INFERRED, callable-target-gated) and independent of import evidence.
        if not has_import_evidence and effective_suffix(str(rc.get("source_file", ""))) in _JS_TS_CALL_SUFFIXES:
            rc["_unresolved_reason"] = "no_import_evidence"      # LOCAL CHANGE (Phase 5)
            rc["_candidates"] = [tgt]
            continue
        if rc.get("via_stub") and not (has_import_evidence or stub_scope_hit):
            continue
        if tgt != caller and (caller, tgt) not in existing_pairs:
            existing_pairs.add((caller, tgt))
            # Promote to EXTRACTED when there's a direct import edge from the
            # caller's file pointing at either the callee symbol itself or the
            # file the callee lives in.
            if has_import_evidence:
                confidence = "EXTRACTED"
                confidence_score = 1.0
            else:
                confidence = "INFERRED"
                # 0.85 rather than 0.8 — the rubric's INFERRED set is discrete
                # and does not contain 0.8 (#2813).
                confidence_score = 0.85
            all_edges.append({
                "source": caller,
                "target": tgt,
                "relation": "calls",
                "context": "call",
                "confidence": confidence,
                "confidence_score": confidence_score,
                "source_file": rc.get("source_file", ""),
                "source_location": rc.get("source_location"),
                "weight": 1.0,
            })

    # Cross-file, language-specific member-call resolution. Runs after the shared
    # call pass so node ids/caller_nids are final; each pass is additive (only the
    # receiver-typed/qualified calls the shared pass skipped) with its own
    # single-definition god-node guard. Registered in graphify.resolver_registry so
    # a new language plugs in without editing this body (#1356 Swift, #1446 Python).
    #
    # #2437: on an incremental rebuild the resolvers must also see the unchanged
    # corpus — its nodes (types/methods, from resolution_nodes above) and its
    # persisted contains/method edges (resolution_context_edges) — or the
    # single-definition guards bail on every changed->unchanged member call. Run
    # them over SCRATCH lists that include the context, then keep only the fresh
    # results: raw_calls come solely from `paths`, so nothing sourced by an
    # unchanged file is ever emitted, and the ambiguity guards count the same
    # candidates a full build would (the context is the whole unchanged corpus).
    _stamp_python_fixture_paths(per_file, root)
    run_language_resolvers(
        paths, per_file, all_nodes, all_edges, resolvers=_LANGUAGE_RESOLVERS
    )
    # LOCAL CHANGE (Phase 5, not in upstream): upstream drops every raw call that did not
    # become an edge ("Every call is resolved. Half of the corpus's rows are these.").
    # We keep the ones that stayed unresolved, so the adapter can emit `unknown` and
    # `ambiguous` edges. A raw call counts as resolved when some `calls` edge from the same
    # caller on the same line points at a node whose label is the callee name.
    _label_by_id = {n["id"]: str(n.get("label", "")).strip("()").lstrip(".") for n in all_nodes if n.get("id")}
    _call_edges_at: dict[tuple, set[str]] = {}
    for _e in all_edges:
        if _e.get("relation") == "calls":
            _call_edges_at.setdefault((_e["source"], _e.get("source_location")), set()).add(
                _label_by_id.get(_e["target"], ""))
    unresolved_calls: list[dict] = []
    for _rc in all_raw_calls:
        _callee = _rc.get("callee", "")
        if not _callee or _rc.get("indirect") or _rc.get("is_mixin"):
            continue
        if _callee in _call_edges_at.get((_rc["caller_nid"], _rc.get("source_location")), ()):
            continue
        _ambiguous = bool(_rc.get("_ambiguous_python_import")) or _rc.get("_unresolved_reason") == "ambiguous_name"
        unresolved_calls.append({
            "caller": _rc["caller_nid"],
            "callee": _callee,
            "receiver": _rc.get("receiver"),
            "is_member_call": bool(_rc.get("is_member_call")),
            "source_file": _rc.get("source_file", ""),
            "source_location": _rc.get("source_location"),
            "status": "ambiguous" if _ambiguous else "unresolved",
            "reason": ("ambiguous_python_import" if _rc.get("_ambiguous_python_import")
                       else _rc.get("_unresolved_reason", "no_candidate")),
            "candidates": list(_rc.get("_candidates") or ()),
        })
    del all_raw_calls, per_file

    # Relativize source_file fields so paths are portable across machines (#555).
    # When the node's id was itself minted from the absolute path, remap it to a
    # portable id and rewrite the edge endpoints that reference it.
    # ``_portable_out_of_root_sf`` is defined above, by ``id_remap`` (#2243).
    ext_id_remap: dict[str, str] = {}
    # General backstop closing the absolute-id leak CLASS (#2231/#2243): any
    # producer that minted an id or edge endpoint as _make_id(<absolute path>)
    # and was reached by no earlier remap (module-top-level raw_calls before
    # #2231, unstamped edges, regex-rescue stubs #2195, ...) still leaks the
    # machine/scan-path slug here. Instead of pattern-matching only the item's
    # OWN id, LEARN the absolute-derived key forms (as-written and resolved)
    # of every file that appears in the batch from the nodes' source_file, map
    # them to the file's canonical id — _file_node_id(rel) in-root, the
    # #1899/#2250 "ext" recipe out-of-root — and rewrite every node id and
    # edge endpoint through that map. Only absolute-derived ids are renamed to
    # their canonical form; a key already owned by a real (differently-minted)
    # node is never remapped, so no edge is fabricated toward a node it did
    # not already reference.
    owned_ids = {n.get("id") for n in all_nodes}
    # sf string -> (relativized source_file, canonical id, absolute-derived
    # key forms). Cached so the path work (resolve() hits the filesystem)
    # runs once per file, not once per node.
    _sf_forms: dict[str, tuple[str, str, tuple[str, ...]]] = {}

    def _sf_entry(sf: str, sf_path: Path) -> tuple[str, str, tuple[str, ...]]:
        cached = _sf_forms.get(sf)
        if cached is not None:
            return cached
        try:
            rel = sf_path.relative_to(root)
        except ValueError:
            # `root` was resolved above but sf_path was not: under a symlinked
            # scan path (macOS /var -> /private/var, a symlinked checkout) the
            # raw form is never "under" root, and the out-of-root branch kept
            # only the basename, so every page.tsx read as one file (#4624).
            # Retry with the DIRECTORY resolved before calling it out-of-root.
            # Only the parent: resolving the file itself would follow a file
            # symlink onto its target and merge the two sources (#2832).
            try:
                rel = (_resolved(sf_path.parent) / sf_path.name).relative_to(root)
            except (ValueError, OSError, RuntimeError):
                rel = None
        if rel is None:
            portable = _portable_out_of_root_sf(sf_path)
            canonical_id = _make_id("ext", portable)
            new_sf = portable
        else:
            # In-root: the same canonical repo-relative form the real file
            # node uses (_file_node_id), so the scan root can never leak into
            # a persisted id. Real file nodes were already remapped by the
            # #2169 pass, so only leftover absolute-derived ids match below
            # (belt-and-braces for #2195 regex-rescue stubs and friends).
            canonical_id = _file_node_id(rel)
            new_sf = rel.as_posix()
        try:
            sf_resolved = sf_path.resolve()
        except (OSError, RuntimeError):
            sf_resolved = sf_path
        # Learn the STEM (extension-dropped) forms too: symbol producers mint
        # compound ids as _make_id(_file_stem(path), name), so a node-less
        # absolute-derived endpoint arrives as <stem-key>_<symbol> and only
        # the stem prefix can identify the file it came from (#2262).
        keys = tuple({
            _make_id(str(sf_path)),
            _make_id(str(sf_resolved)),
            _make_id(_file_stem(sf_path)),
            _make_id(_file_stem(sf_resolved)),
        })
        entry = (new_sf, canonical_id, keys)
        _sf_forms[sf] = entry
        return entry

    for item in all_nodes + all_edges + unresolved_calls:
        sf = item.get("source_file")
        if sf:
            sf_path = Path(sf)
            if sf_path.is_absolute():
                new_sf, canonical_id, keys = _sf_entry(str(sf), sf_path)
                if "id" in item:
                    for key in keys:
                        if key == canonical_id or key in ext_id_remap:
                            continue
                        if key in owned_ids and item.get("id") != key:
                            # The key is a real node's id minted some other way —
                            # renaming it (or edges onto it) would corrupt the graph.
                            # The node that owns it registers it itself when its own
                            # id IS the absolute-derived form (#2195 stub).
                            continue
                        ext_id_remap[key] = canonical_id
                item["source_file"] = new_sf
        df = item.get("definition_file")
        if df:
            df_path = Path(df)
            if df_path.is_absolute():
                new_df, _, _ = _sf_entry(str(df), df_path)
                item["definition_file"] = new_df
        # A parked member call records the call-SITE file (the .m), which differs
        # from the caller node's own source_file (often the .h) and so is not
        # relativized by the source_file arm above. Left absolute it leaks the
        # checkout path into graph.json and into the cross-repo edge built from it
        # (#3152 parking carries names only for the same reason). Relativize it
        # here, where the canonical source_file form is already computed.
        md = item.get("metadata")
        if isinstance(md, dict):
            for _pc in md.get(UNRESOLVED_CALLS_KEY) or ():
                _pf = isinstance(_pc, dict) and _pc.get("file")
                if _pf and Path(_pf).is_absolute():
                    _pc["file"], _, _ = _sf_entry(str(_pf), Path(_pf))

    if ext_id_remap:
        # Bash entrypoint ids are the file-level id + "__entry"
        # (extractors/bash.py); rewrite the suffixed form of any learned key
        # the same way so a script-invocation endpoint can't keep the slug.
        _ENTRY = "__entry"

        def _canon(nid: str) -> str:
            if nid in ext_id_remap:
                return ext_id_remap[nid]
            if nid.endswith(_ENTRY) and nid[: -len(_ENTRY)] in ext_id_remap:
                return ext_id_remap[nid[: -len(_ENTRY)]] + _ENTRY
            if nid not in owned_ids:
                # Node-less suffixed-compound endpoint (#2262): an id minted
                # as _make_id(<absolute stem>, <symbol>) by a producer that
                # never materialized the node. No node ever registers it, so
                # rewrite by longest learned prefix: the endpoint stays
                # dangling (no node is fabricated) but becomes
                # machine-portable. Ids owned by real nodes are never
                # touched (guard above), and only absolute-path-derived
                # prefixes are in ext_id_remap, so ordinary ids can't match.
                idx = nid.rfind("_")
                while idx > 0:
                    canonical = ext_id_remap.get(nid[:idx])
                    if canonical is not None:
                        return canonical + nid[idx:]
                    idx = nid.rfind("_", 0, idx)
            return nid

        for n in all_nodes:
            if n.get("id"):
                n["id"] = _canon(n["id"])
        for e in all_edges:
            if e.get("source"):
                e["source"] = _canon(e["source"])
            if e.get("target"):
                e["target"] = _canon(e["target"])
        for u in unresolved_calls:
            u["caller"] = _canon(u["caller"])
            u["candidates"] = [_canon(c) for c in u["candidates"]]

    # origin_file is an internal disambiguation hint (#1462): the colliding-id pass
    # above reads it to keep same-named cross-file stubs distinct, after which nothing
    # consumes it. Drop it from the returned nodes so it never ships into graph.json as
    # an absolute, machine-specific path — the same "no absolute paths in output"
    # contract that relativizes source_file just above (#555, #932). The per-file AST
    # cache keeps its own copy, which is what the colliding-id pass reads on a cache hit.
    for n in all_nodes:
        n.pop("origin_file", None)
    # `_callable` / `_callable_class` are deliberately NOT popped (#2438): they
    # persist into graph.json — the same underscore-provenance precedent as
    # `_origin` below — so an incremental rebuild can hand them back as
    # resolution context and the indirect_call callable guard keeps working for
    # targets in unchanged files. Callability is never inferred from a persisted
    # label (that would reintroduce the #1566/#2137 data-symbol false positives);
    # a graph written before the markers existed simply fails closed until its
    # files are re-extracted.

    # local_alias is a transient import-resolution hint (#2082), same shape as
    # target_file (#1814): it exists only so the module arm of
    # _resolve_python_member_calls (run above via run_language_resolvers) can
    # match an aliased receiver against the import edge it came from. Nothing
    # reads it after that pass runs, so drop it here rather than let an internal
    # local variable name ship into graph.json. Popped post-resolution, unlike
    # target_file (which _disambiguate_colliding_node_ids pops earlier in the
    # pipeline) — local_alias must survive until run_language_resolvers has run,
    # so it cannot be popped at that earlier point without breaking the fix.
    for e in all_edges:
        e.pop("local_alias", None)
        e.pop("_python_plain_import", None)

    # Tag AST provenance so the incremental watch rebuild can distinguish
    # AST-extracted nodes from semantic/LLM nodes. On a full re-extraction
    # the watcher drops any AST-marked node missing from the fresh output
    # even when its source file still exists (#1116). Edges carry the same
    # marker so edge eviction can be tier-scoped: re-extracting a source
    # replaces its AST edges without evicting the semantic edges the AST
    # pass cannot regenerate (#1865).
    for n in all_nodes:
        n["_origin"] = "ast"
    for e in all_edges:
        e["_origin"] = "ast"

    # Canonicalize source_file to POSIX on every node AND edge (#2625).
    #
    # Extractors build source_file from the Path they were handed, so a run
    # given RELATIVE inputs keeps the native separator on Windows. Only the
    # relativizing branch of _sf_entry above ever calls as_posix(), so a single
    # extraction could emit `src\lib\content.ts` and `src/pages/index.astro`
    # side by side. source_file is compared as a STRING downstream
    # (build._norm_source_file keying, _derive_prune_root, dedup, and
    # analyze.find_import_cycles, which matches an edge's source_file against a
    # node's by equality), so two spellings are two different files — the
    # fragmentation of #683, and the reason the CLI path (which passes an
    # explicit root) looked correct while the library entry point did not.
    #
    # Safe as a final pass: ids are minted through make_id, which collapses
    # every non-word character — `\` and `/` alike — to `_`, so canonicalizing
    # the separator here cannot desync an id from its source_file.
    #
    # PurePath is the NATIVE flavour on purpose: on POSIX a backslash is a legal
    # filename character and must be left alone, so this only rewrites paths on
    # the platform where `\` is actually a separator.
    for _item in (*all_nodes, *all_edges, *unresolved_calls):
        _sf = _item.get("source_file")
        if _sf and "\\" in str(_sf):
            _item["source_file"] = PurePath(_sf).as_posix()
        _df = _item.get("definition_file")
        if _df and "\\" in str(_df):
            _item["definition_file"] = PurePath(_df).as_posix()

    return {
        "nodes": all_nodes,
        "edges": all_edges,
        "unresolved_calls": unresolved_calls,   # LOCAL CHANGE (Phase 5), see above
        "input_tokens": 0,
        "output_tokens": 0,
        # Surfaces failed/empty AST sources to the CLI so the incremental
        # manifest does not freeze them as processed (#2543). Callers that
        # only read nodes/edges ignore this key.
        "failed_sources": _failed_sources,
        # Surfaces files the extractor declined by design (zero nodes but not a
        # failure) so the manifest can mark the emptiness intentional and the
        # #2543 heal stops re-queuing them every incremental (#2879).
        "skipped_sources": _skipped_sources,
        # Successful extraction (including deliberate declines) authorizes
        # replacement. A failed source must keep its last good contribution,
        # not turn a dispatch attempt into permission to delete it (#3411).
        "extracted_sources": [str(p) for p in paths if str(p) not in _failed_seen],
    }
