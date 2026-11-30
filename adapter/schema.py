"""Our schema for blocks and edges (docs/spec_indexing.md).

Every field the adapter cannot fill from Graphify output is ``None``; it is never
guessed. See ``adapter/graphify_adapter.py`` for the mapping and the gap list.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Edge kinds from the spec (containment, import, call, type reference, inheritance, implements) plus
# `indirect_call` (a callback passed by name), added by decision in Phase 5, and `shared_state` (Phase 7: a block
# that writes an instance attribute / module global -> a block that reads it).
EDGE_KINDS = ("containment", "import", "call", "type_ref", "inheritance", "implements", "indirect_call",
              "shared_state")
# Resolution statuses from the spec.
STATUSES = ("known", "unknown", "ambiguous", "external")


@dataclass(frozen=True)
class Block:
    id: str                          # identity key: "<file>::<name path>[#sig:<digest>]"
    file: str                        # repo-relative POSIX path
    name_path: str                   # "" for the file-level block; "Account.deposit" for a method
    kind: str                        # file | function | method | class | interface | type | enum | class_like
                                     # (class_like only when the tree-sitter pass could not refine it)
    start_line: int | None
    end_line: int | None             # from the adapter's tree-sitter pass (adapter/ts_pass.py); Graphify has none
    content_hash: str | None         # same pass: normalized own text (no whitespace/comments, name elided)
    param_sig_digest: str | None     # same pass: digest of the parameter list (None for non-callables)
    graphify_id: str | None          # provenance (None for blocks only the tree-sitter pass saw, e.g. overloads)
    origin: str = "graphify"         # "graphify" | "treesitter"
    # per-block facts from the tree-sitter pass (Phase 9); the file-level block has none
    decorators: tuple[tuple[str, str | None], ...] = ()   # (text without "@", root identifier)
    exported: bool = False
    signature: str | None = None     # declaration text from its start to where the body begins


@dataclass(frozen=True)
class Edge:
    source: str                      # Block.id
    target_block: str | None         # Block.id when the target is a block in the repo
    target_external: str | None      # external name when it resolves outside the repo
    kind: str                        # one of EDGE_KINDS
    status: str                      # one of STATUSES
    line: int | None                 # source line of the reference (None if Graphify has none)
    # provenance, copied from Graphify and never altered (graphify_relation == "": an edge we derived ourselves,
    # graphify_context then says from what)
    graphify_relation: str
    graphify_confidence: str | None
    graphify_confidence_score: float | None
    graphify_context: str | None
    # unknown/ambiguous call edges (no block target): the callee name as written, and the candidate blocks
    target_name: str | None = None
    candidates: tuple[str, ...] = ()
    receiver: str | None = None      # `acct` in `acct.deposit()` (unknown/ambiguous calls only)
    # shared_state only: what is shared ("attr:<class block id>.<attr>" or "global:<file>:<name>") and the line
    # of the read in the target block (`line` is the write in the source block)
    state_key: str | None = None
    target_line: int | None = None


@dataclass(frozen=True)
class Unmapped:
    """A Graphify edge deliberately not turned into an Edge, with the reason."""
    reason: str
    edge: dict


@dataclass
class AdaptResult:
    blocks: list[Block] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    unmapped: list[Unmapped] = field(default_factory=list)   # edges with no kind in our schema
    folded: list[dict] = field(default_factory=list)         # edges between a block and a non-block node it owns
    diagnostics: list[str] = field(default_factory=list)
