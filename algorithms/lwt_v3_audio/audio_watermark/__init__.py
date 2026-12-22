"""LWT watermark reproduction; see docs/assumptions.md before citing results."""
from .core import Config, embed, extract, capacity

from .v3 import Profile, embed_v3, extract_v3

__all__ = ["Config", "embed", "extract", "capacity", "Profile", "embed_v3", "extract_v3"]
