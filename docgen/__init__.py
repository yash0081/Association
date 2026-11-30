"""Phase 27: render the design doc (Markdown + JSON sidecar) and run the whole pipeline: ``doc <repo> --base <ref> --head <ref>``."""
from .checks import check_anchors, check_changed_lines, check_deterministic
from .config import DocConfig
from .load import final_input, render_input
from .pipeline import DocResult, StageRecord, run_doc
from .render import RenderInput, Rendered, anchor_of, render

__all__ = ["check_anchors", "check_changed_lines", "check_deterministic", "DocConfig", "final_input", "render_input", "DocResult", "StageRecord", "run_doc", "RenderInput", "Rendered",
           "anchor_of", "render"]
