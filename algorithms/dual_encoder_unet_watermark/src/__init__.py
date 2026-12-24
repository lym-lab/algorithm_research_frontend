"""水印复现工程：信号处理、网络结构、损失与攻击。"""

from .dsp import (  # noqa: F401
    STFTConfig,
    bit_frame_index,
    expand_bits,
    fit_length,
    istft,
    local_max_pool,
    magnitude_phase,
    merge_bands,
    pm1_to_bits,
    segment_bounds,
    segment_mean,
    split_bands,
    stft,
)
from .models import AudioWatermarkNet  # noqa: F401

__all__ = [
    "STFTConfig",
    "AudioWatermarkNet",
    "stft",
    "istft",
    "split_bands",
    "merge_bands",
    "expand_bits",
    "local_max_pool",
    "segment_bounds",
    "bit_frame_index",
]
