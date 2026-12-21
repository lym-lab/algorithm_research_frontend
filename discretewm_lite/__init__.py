"""Lightweight, independently importable DiscreteWM reproduction."""

from .api import embed, extract
from .config import ModelConfig
from .models.model import DiscreteWMLite

__all__ = ["DiscreteWMLite", "ModelConfig", "embed", "extract"]
__version__ = "0.1.0"
