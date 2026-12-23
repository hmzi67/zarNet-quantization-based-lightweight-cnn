"""ZarNet: a quantization-robust lightweight CNN for wheat disease classification."""

from .data import CLASSES
from .model import ZarNet, build_model

__all__ = ["CLASSES", "ZarNet", "build_model"]
