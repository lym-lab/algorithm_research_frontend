"""Error types shared by the HTTP layer and the pipelines."""
from __future__ import annotations


class PipelineError(ValueError):
    """A request the algorithm cannot serve; surfaces as a readable client error."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class JobTimeout(RuntimeError):
    """Cooperative deadline hit at a stage boundary."""

    def __init__(self, stage: str):
        super().__init__(f"处理超时，停在阶段 {stage!r}")
        self.stage = stage
