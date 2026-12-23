"""Locate the SS-TD package when pytest starts at the course repository root."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
