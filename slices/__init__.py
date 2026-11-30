"""Phase 24: decide which blocks to slice and build the progressive reveal (see ``slices.run``)."""
from .annotate import annotate, notes_of
from .build import Dep, attach_context, build_reveals, cell_views, check_slices, plan_block, valuation
from .config import SlicesConfig
from .load import inputs_from_run
from .model import BlockIn, Reveal, SlicesInput, slice_id
from .run import BlockOut, SlicesResult, run_slices

__all__ = ["annotate", "notes_of", "Dep", "attach_context", "build_reveals", "cell_views", "check_slices", "plan_block", "valuation", "SlicesConfig",
           "inputs_from_run", "BlockIn", "Reveal", "SlicesInput", "slice_id", "BlockOut", "SlicesResult", "run_slices"]
