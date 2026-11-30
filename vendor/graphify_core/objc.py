# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extractors/objc.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: only _objc_category_base_stem (+helper) used by the id-remap pass (user-approved, manifest gap).

from __future__ import annotations

import re


# A category stem splits only when both halves look like plain ObjC identifiers, so
# `C++Bridge.h` and `Foo+.h` are left intact.
_OBJC_STEM_PART = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _objc_category_base_stem(stem: str) -> str:
    """Strip an ObjC category/extension suffix from a file stem (``Foo+Cat`` -> ``Foo``).

    A category (``@interface Foo (Cat)``) or class extension (``@interface Foo ()``)
    declares members of an EXISTING class, so its class node must key to the same id
    as ``Foo.h``'s ``@interface Foo`` instead of minting a second class node (#1556).
    Only the final path segment is considered, and only a well-formed
    ``Name+Suffix`` pair is split.

    Mirrors ``_decldef_class_stem``, which already compares sibling header/impl files
    by the stem before ``+``.
    """
    head, sep, tail = stem.rpartition("/")
    base, plus, suffix = tail.partition("+")
    if not plus or not _OBJC_STEM_PART.fullmatch(base) or not _OBJC_STEM_PART.fullmatch(suffix):
        return stem
    return f"{head}{sep}{base}"
