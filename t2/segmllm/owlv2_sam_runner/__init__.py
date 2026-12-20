"""OWLv2 + SAM runtime adapter for AgroVG T2 evaluation."""

from .inferencer import infer_query
from .loader import load_owlv2_sam

__all__ = ["infer_query", "load_owlv2_sam"]
