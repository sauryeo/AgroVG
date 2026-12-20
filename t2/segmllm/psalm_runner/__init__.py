"""AgroVG adapter for the official PSALM runtime."""

from .inferencer import infer_query
from .loader import load_psalm

__all__ = ["infer_query", "load_psalm"]
