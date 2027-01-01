"""Adapter protocol shared by every protection method."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass(frozen=True)
class MethodInfo:
    id: str
    name: str
    subtitle: str
    status: str  # "ready" | "planned"
    description: str
    fields: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "subtitle": self.subtitle,
            "status": self.status,
            "description": self.description,
            "fields": self.fields,
        }


class AdapterError(Exception):
    """Bad input supplied by the caller."""


class AdapterBusy(Exception):
    """Inference slot is occupied for too long."""


class Adapter(ABC):
    info: MethodInfo

    @abstractmethod
    def protect(self, input_path: Path, params: Dict[str, Any], job_dir: Path) -> Dict[str, Any]:
        """Embed / protect the audio and return a JSON-serialisable result."""

    @abstractmethod
    def verify(self, input_path: Path, job_dir: Path, job_result: Dict[str, Any]) -> Dict[str, Any]:
        """Recover the payload from a (possibly attacked) audio file."""

    def missing_weights(self) -> str:
        """Return a human-readable reason when required weights are absent, else an empty string."""
        return ""

    def busy(self) -> bool:
        return False