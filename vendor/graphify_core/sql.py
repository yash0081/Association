# Vendored from Graphify (https://github.com/Graphify-Labs/graphify), Apache-2.0.
# See LICENSE and NOTICE in this directory.
# Source: graphify/extractors/sql.py
# Commit: 290cacaf82be5a35007fae5d06342a042fa89db7 (tag v0.9.122)
# Partial copy: only _norm_ident (+helper) called by _rewire_unique_stub_nodes (user-approved, manifest gap).

from __future__ import annotations


def _clean_part(part: str) -> str:
    """One name part without T-SQL brackets. The parser hands over `dbo].[Orders`
    for `[dbo].[Orders]`, so a part may keep only one of its two brackets; `]]`
    inside a bracketed name is an escaped `]`."""
    return part.removeprefix("[").removesuffix("]").replace("]]", "]")


def _norm_ident(name: str) -> str:
    """Normalize a SQL identifier for name-based reference resolution.

    Splits on `.`, strips one pair of surrounding delimiters from each part
    (double quotes for Postgres/ANSI, backticks for MySQL, brackets for
    T-SQL), lowercases, and rejoins. So `"public"."users"`, `public.users`,
    and `PUBLIC.USERS` all normalize to `public.users`, and `[dbo].[Orders]`,
    the parser's `dbo].[Orders` and `dbo.Orders` to `dbo.orders`. Used ONLY for
    `table_nids` keys and lookups — node ids and display labels keep the
    original text.
    """
    if "@" in name:
        tbl, link = name.split("@", 1)
        return f"{_norm_ident(tbl)}@{_norm_ident(link)}"
    parts = []
    for part in name.split("."):
        p = part.strip()
        if len(p) >= 2 and p[0] == p[-1] and p[0] in ('"', "`"):
            p = p[1:-1]
        else:
            p = _clean_part(p)
        parts.append(p.lower())
    return ".".join(parts)
