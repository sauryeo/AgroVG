"""PixelLM runtime adapter for AgroVG T2."""

from .inferencer import infer_query
from .loader import load_pixellm

__all__ = ["infer_query", "load_pixellm"]
