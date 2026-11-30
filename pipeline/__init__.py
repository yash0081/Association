"""Phase 11: the end-to-end run (`python -m pipeline index <repo> --base <ref> --head <ref>`)."""
from .run import PipelineConfig, is_dependency_file, run_index

__all__ = ["PipelineConfig", "run_index", "is_dependency_file"]
