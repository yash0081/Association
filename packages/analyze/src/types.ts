export type BlockKind =
  | "function"
  | "method"
  | "class"
  | "type"
  | "enum"
  | "interface"
  | "field"
  | "fallback_hunk"
  | "config"
  | "docs"
  | "file";

export type BlockStatus = "added" | "modified" | "deleted" | "moved";

export type Resolution = "known" | "unknown" | "ambiguous";

export type EdgeKind =
  | "contains"
  | "imports"
  | "calls"
  | "type_ref"
  | "inherits"
  | "implements"
  | "shared_state";

export interface TagSpan {
  kind: BlockKind | "call" | "type" | "name";
  role: "definition" | "reference";
  name: string;
  start_line: number; // 1-based
  end_line: number;
  start_col: number;
  end_col: number;
}

export interface ImportFact {
  source: string;
  names: string[];
  is_type_only?: boolean;
}

export interface ExportFact {
  name: string;
  kind: string;
}

export interface FileFacts {
  path: string;
  language: string | null;
  content_sha: string;
  definitions: TagSpan[];
  references: TagSpan[];
  imports: ImportFact[];
  exports: ExportFact[];
  parse_error?: string;
}

export interface CodeBlock {
  id: string;
  session_id: string;
  file_path: string;
  old_path: string | null;
  name_path: string;
  overload_n: number;
  kind: BlockKind;
  status: BlockStatus;
  start_line: number;
  end_line: number;
  side: "old" | "new" | "both";
  content_sha: string;
  is_diffed: boolean;
}

export interface DepEdge {
  from_block: string;
  to_block: string;
  kind: EdgeKind;
  resolution: Resolution;
  strength: number;
  name: string | null;
}

export interface ContextLink {
  diff_block_id: string;
  context_block_id: string;
  direction: "out" | "in";
  strength: number;
  edge_kind: EdgeKind;
}
