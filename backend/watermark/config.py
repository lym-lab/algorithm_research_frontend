"""Algorithm configuration and per-channel capacity for the first release."""

from dataclasses import dataclass
import math
from numbers import Integral, Real


def _require_integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}; bool is not allowed")


@dataclass(frozen=True)
class WatermarkConfig:
    embed_rate_bps: int = 10
    gamma: float = 0.136
    t0: float = 0.99
    t1: float = 0.80
    alpha_step: float = 0.10
    pn_seed: int = 42
    sync_code: str = "1101010110100011"
    payload_bits: int = 32

    def __post_init__(self):
        _require_integer("embed_rate_bps", self.embed_rate_bps, 1)
        if self.embed_rate_bps not in (10, 20):
            raise ValueError("embed_rate_bps must be 10 or 20")
        _require_integer("pn_seed", self.pn_seed, 0)
        _require_integer("payload_bits", self.payload_bits, 1)
        for name in ("gamma", "t0", "t1", "alpha_step"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite real number; bool is not allowed")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{name} must be a finite real number")
        if not 0 <= self.t1 < self.t0 <= 1:
            raise ValueError("thresholds must satisfy 0 <= t1 < t0 <= 1")
        if not 0 < self.gamma <= 1:
            raise ValueError("gamma must satisfy 0 < gamma <= 1")
        if not 0 < self.alpha_step <= 1:
            raise ValueError("alpha_step must satisfy 0 < alpha_step <= 1")
        if (not isinstance(self.sync_code, str) or len(self.sync_code) != 16
                or any(bit not in "01" for bit in self.sync_code)):
            raise ValueError("sync_code must contain exactly 16 binary digits")
        self.coefficient_count(44100)

    @property
    def sync_length(self):
        return len(self.sync_code)

    @property
    def block_length(self):
        return 2 * self.sync_length + self.payload_bits

    @property
    def decision_threshold(self):
        return (self.t0 + self.t1) / 2

    def frame_length(self, sample_rate):
        _require_integer("sample_rate", sample_rate, 1)
        if sample_rate != 44100:
            raise ValueError("sample_rate must be 44100 Hz in the first release")
        return sample_rate // self.embed_rate_bps

    def coefficient_count(self, sample_rate):
        count = math.floor(self.gamma * self.frame_length(sample_rate))
        if count < 2:
            raise ValueError("gamma and frame length must select at least 2 DCT coefficients")
        return count


@dataclass(frozen=True)
class CapacityInfo:
    sample_count: int
    sample_rate: int
    frame_length: int
    total_frames: int
    block_length: int
    repeat_count: int
    embedded_bits: int
    unused_frames: int
    tail_samples: int


class InsufficientCapacityError(ValueError):
    """Capacity failure carrying the computed statistics in ``capacity``."""

    def __init__(self, capacity):
        self.capacity = capacity
        super().__init__(
            f"Insufficient capacity: {capacity.total_frames} frames available, "
            f"{capacity.block_length} required for one complete watermark block"
        )


def calculate_capacity(sample_count, sample_rate, config):
    """Plan complete blocks using samples per channel; raise if none fit."""
    _require_integer("sample_count", sample_count, 0)
    if not isinstance(config, WatermarkConfig):
        raise ValueError("config must be a WatermarkConfig")
    frame_length = config.frame_length(sample_rate)
    total_frames, tail_samples = divmod(sample_count, frame_length)
    repeat_count, unused_frames = divmod(total_frames, config.block_length)
    capacity = CapacityInfo(
        sample_count=sample_count,
        sample_rate=sample_rate,
        frame_length=frame_length,
        total_frames=total_frames,
        block_length=config.block_length,
        repeat_count=repeat_count,
        embedded_bits=repeat_count * config.block_length,
        unused_frames=unused_frames,
        tail_samples=tail_samples,
    )
    if repeat_count == 0:
        raise InsufficientCapacityError(capacity)
    return capacity
