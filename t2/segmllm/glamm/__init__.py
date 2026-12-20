"""GLaMM adapter for AgroVG T2 mask evaluation."""

from .inferencer import infer_query
from .loader import load_glamm

__all__ = ["infer_query", "load_glamm"]
