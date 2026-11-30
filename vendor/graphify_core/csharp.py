# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extractors/csharp.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: only two tiny helpers called by _rewire_unique_stub_nodes (user-approved, manifest gap).

from __future__ import annotations

from .rcfile import effective_suffix


_DOTNET_SOURCE_EXTS = (".cs", ".razor", ".cshtml")


def _is_cs_file(value: object) -> bool:
    return isinstance(value, str) and effective_suffix(value) == ".cs"


def _is_dotnet_source_file(value: object) -> bool:
    return isinstance(value, str) and effective_suffix(value) in _DOTNET_SOURCE_EXTS
