"""Grounded-SAM runtime adapter for AgroVG T2 evaluation."""

from .inferencer import infer_query
from .loader import load_grounded_sam

__all__ = ["infer_query", "load_grounded_sam"]
