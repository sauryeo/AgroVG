"""X-Decoder runtime adapter for AgroVG T2."""

from .inferencer import infer_query
from .loader import load_xdecoder

__all__ = ["infer_query", "load_xdecoder"]
