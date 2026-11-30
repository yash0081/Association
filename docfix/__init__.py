"""Phase 26: the correction loop over the whole doc model (HLD, cells, slices, requirements, links); see ``docfix.loop``."""
from .checks import CHECKS, run_check
from .config import DocFixConfig
from .critic import CriticStats, review_cells
from .fixes import Fix, edit_hld, move_block, reorder_columns, reslice
from .load import load_model, model_from_result
from .loop import DocFix, DocFixResult, marginal_gain
from .model import Derived, DocModel, FixError
from .prompts import correction_prompt, critic_prompt
from .session import DocSession
from .tools import MAIN_TOOLS, doc_header

__all__ = ["CHECKS", "run_check", "DocFixConfig", "CriticStats", "review_cells", "Fix", "edit_hld", "move_block", "reorder_columns", "reslice", "load_model",
           "model_from_result", "DocFix", "DocFixResult", "marginal_gain", "Derived", "DocModel", "FixError", "correction_prompt", "critic_prompt", "DocSession",
           "MAIN_TOOLS", "doc_header"]
