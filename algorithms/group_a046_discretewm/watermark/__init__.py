"""Public file-based entry points for the A046 audio watermark project."""

from .api import (
    ModelCheckpointError, ModelContractError, ModelUnavailableError,
    WatermarkPipeline, embed, extract,
)

__all__ = [
    "embed", "extract", "WatermarkPipeline", "ModelCheckpointError",
    "ModelContractError", "ModelUnavailableError",
]
