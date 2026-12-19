"""Explicit whole-signal scaling context and absolute frame-boundary mapping."""

from dataclasses import dataclass
from fractions import Fraction
import math
from numbers import Integral, Real

from config import CapacityInfo, WatermarkConfig, calculate_capacity


@dataclass(frozen=True)
class ReframeContext:
    original_sample_count: int | None = None
    length_scale: float | None = None

    def __post_init__(self):
        if (self.original_sample_count is None) == (self.length_scale is None):
            raise ValueError("Provide exactly one of original_sample_count or length_scale")
        if self.original_sample_count is not None:
            value = self.original_sample_count
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError("original_sample_count must be a positive integer")
        else:
            value = self.length_scale
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError("length_scale must be a finite positive real number")
            try:
                valid = math.isfinite(value) and value > 0
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("length_scale must be a finite positive real number")


@dataclass(frozen=True)
class ReframePlan:
    capacity: CapacityInfo
    received_sample_count: int
    original_sample_count: int | None
    planning_sample_count: int
    capacity_is_estimated: bool
    scale_numerator: int
    scale_denominator: int
    boundaries: tuple[int, ...]
    frame_lengths: tuple[int, ...]
    coefficient_counts: tuple[int, ...]


def build_reframe_plan(received_sample_count, sample_rate, config, context):
    """Map source j*L boundaries with nearest rounding, half values upward.

    A ratio-only context estimates source extent by floor(R/r); its capacity
    can differ at frame boundaries if the supplied ratio or R was rounded.
    The model assumes matching origins and uniform scaling over the whole file.
    """
    if (isinstance(received_sample_count, bool)
            or not isinstance(received_sample_count, Integral) or received_sample_count <= 0):
        raise ValueError("received_sample_count must be a positive integer")
    if not isinstance(context, ReframeContext):
        raise ValueError("reframe must be a ReframeContext")
    if not isinstance(config, WatermarkConfig):
        raise ValueError("config must be a WatermarkConfig")
    length = config.frame_length(sample_rate)
    if context.original_sample_count is not None:
        source_count = int(context.original_sample_count)
        ratio = Fraction(int(received_sample_count), source_count)
    else:
        ratio = Fraction(str(context.length_scale))
        source_count = int(received_sample_count) * ratio.denominator // ratio.numerator
    if ratio * length < 1:
        raise ValueError("Mapped frames are shorter than one sample")
    capacity = calculate_capacity(source_count, sample_rate, config)
    numerator, denominator = ratio.numerator, ratio.denominator
    boundaries = tuple(
        (2 * index * length * numerator + denominator) // (2 * denominator)
        for index in range(capacity.embedded_bits + 1)
    )
    frame_lengths = tuple(end - start for start, end in zip(boundaries, boundaries[1:]))
    counts = tuple(math.floor(config.gamma * size) for size in frame_lengths)
    if boundaries[-1] > received_sample_count or any(size <= 0 for size in frame_lengths):
        raise ValueError("Mapped frame boundaries must be increasing and within received audio")
    if any(count < 2 for count in counts):
        raise ValueError("Every mapped frame must provide at least 2 DCT coefficients")
    return ReframePlan(
        capacity, int(received_sample_count), context.original_sample_count, source_count,
        context.original_sample_count is None, numerator, denominator,
        boundaries, frame_lengths, counts,
    )
