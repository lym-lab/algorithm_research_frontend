"""An independent reversible PCM carrier using prediction-error histogram shifting."""

from hashlib import blake2s
from dataclasses import dataclass
from struct import Struct

import numpy as np

from audio_carrier import unique_chunk
from audio_privacy import MAX_WAV, decode_wav


MAGIC = b"IRH1"
HEADER = Struct("<4shhI16s")
HEADER_BITS = HEADER.size * 8
EXPANDED_MAGIC = b"IRH2"
EXPANDED_HEADER = Struct("<4shhHBBI16s")
EXPANDED_HEADER_BITS = EXPANDED_HEADER.size * 8
RESIDUAL_MIN, RESIDUAL_MAX = -16384, 16383
RESIDUAL_BINS = RESIDUAL_MAX - RESIDUAL_MIN + 1
EXPANSION_WIDTHS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


class CapacityError(ValueError):
    def __init__(self, capacity_bytes):
        self.capacity_bytes = capacity_bytes
        super().__init__(f"PCM carrier capacity is {capacity_bytes} payload bytes")


def _layout(wav, header_bits=HEADER_BITS):
    if len(wav) > MAX_WAV:
        raise ValueError("WAV exceeds the input size limit")
    audio = decode_wav(wav)
    chunk = unique_chunk(wav, b"data")
    if chunk is None or chunk[3] - chunk[2] != len(audio.pcm):
        raise ValueError("Expected a single complete PCM data chunk")
    _, _, start, end, _ = chunk
    pcm = np.frombuffer(audio.pcm, dtype="<i2").copy()
    if pcm.size < header_bits + audio.channels * 2:
        raise CapacityError(0)
    # Both headers use a multiple of four samples, so pairs start on frame boundaries.
    pairs = (pcm.size - header_bits) // (audio.channels * 2)
    body = pcm[header_bits:header_bits + pairs * audio.channels * 2]
    body = body.reshape(pairs, 2, audio.channels)
    reference = body[:, 0, :].astype(np.int32)
    updated = body[:, 1, :]
    residuals = updated.astype(np.int32) - reference
    # This symmetric reference band makes every admissible residual safe in int16.
    eligible = (reference >= -16384) & (reference <= 16384)
    return start, end, pcm, updated, residuals, eligible


def _checksum(wav, payload):
    digest = blake2s(wav, digest_size=16)
    digest.update(payload)
    return digest.digest()


def _peak_and_gap(residuals, eligible):
    histogram = _histogram(residuals, eligible)
    peak_bin = int(histogram.argmax())
    empty_bins = np.flatnonzero(histogram == 0)
    if not histogram[peak_bin] or not empty_bins.size:
        raise CapacityError(0)
    gap_bin = int(empty_bins[np.abs(empty_bins - peak_bin).argmin()])
    capacity = max(0, (int(histogram[peak_bin]) - HEADER_BITS) // 8)
    return peak_bin + RESIDUAL_MIN, gap_bin + RESIDUAL_MIN, capacity


def _histogram(residuals, eligible):
    in_range = (residuals >= RESIDUAL_MIN) & (residuals <= RESIDUAL_MAX)
    return np.bincount(residuals[eligible & in_range] - RESIDUAL_MIN, minlength=RESIDUAL_BINS)


def embed(wav, payload):
    """Return a same-size WAV and the exact payload capacity for this layout."""
    if not payload:
        raise ValueError("A nonempty payload is required")
    start, end, pcm, updated, residuals, eligible = _layout(wav)
    peak, gap, capacity = _peak_and_gap(residuals, eligible)
    if len(payload) > capacity:
        raise CapacityError(capacity)
    direction = 1 if gap > peak else -1
    signed_distance = (residuals - peak) * direction
    shift = eligible & (signed_distance > 0) & (signed_distance < abs(gap - peak))
    updated[shift] += direction

    saved = (pcm[:HEADER_BITS] & 1).astype(np.uint8)
    bits = np.concatenate((saved, np.unpackbits(np.frombuffer(payload, dtype=np.uint8))))
    rows, channels = np.nonzero(eligible & (signed_distance == 0))
    updated[rows[:bits.size], channels[:bits.size]] += bits.astype(np.int16) * direction

    header = HEADER.pack(MAGIC, peak, gap, len(payload), _checksum(wav, payload))
    header_bits = np.unpackbits(np.frombuffer(header, dtype=np.uint8))
    pcm[:HEADER_BITS] = (pcm[:HEADER_BITS] & -2) | header_bits
    return wav[:start] + pcm.tobytes() + wav[end:], capacity


def extract(carrier):
    """Recover both the payload and every original WAV byte; verify a checksum."""
    start, end, pcm, updated, residuals, eligible = _layout(carrier)
    header = np.packbits(pcm[:HEADER_BITS] & 1).tobytes()
    magic, peak, gap, length, checksum = HEADER.unpack(header)
    if (magic != MAGIC or not length or peak == gap
            or not all(RESIDUAL_MIN <= value <= RESIDUAL_MAX for value in (peak, gap))):
        raise ValueError("Invalid PCM carrier header")
    direction = 1 if gap > peak else -1
    signed_distance = (residuals - peak) * direction
    slots = eligible & ((signed_distance == 0) | (signed_distance == 1))
    bit_count = HEADER_BITS + length * 8
    encoded = signed_distance[slots]
    if encoded.size < bit_count or encoded[bit_count:].any():
        raise ValueError("Invalid PCM carrier payload length")
    bits = encoded[:bit_count].astype(np.uint8)
    payload = np.packbits(bits[HEADER_BITS:]).tobytes()
    restore = eligible & (signed_distance > 0) & (signed_distance <= abs(gap - peak))
    updated[restore] -= direction
    pcm[:HEADER_BITS] = (pcm[:HEADER_BITS] & -2) | bits[:HEADER_BITS]
    original = carrier[:start] + pcm.tobytes() + carrier[end:]
    if _checksum(original, payload) != checksum:
        raise ValueError("PCM carrier checksum mismatch")
    return original, payload


@dataclass(frozen=True)
class Expansion:
    left: int
    gap: int
    width: int
    bits_per_sample: int
    capacity_bytes: int

    @property
    def right(self):
        return self.left + self.width

    @property
    def extra_bins(self):
        return self.width * ((1 << self.bits_per_sample) - 1)


def _expansion_plan(residuals, eligible, max_change):
    if not 1 <= max_change <= 1024:
        raise ValueError("Maximum PCM change must be between 1 and 1024 counts")
    histogram = _histogram(residuals, eligible)
    occupied = np.flatnonzero(histogram)
    if not occupied.size:
        return None
    boundaries = np.concatenate(([-1], occupied, [RESIDUAL_BINS]))
    gap_starts = boundaries[:-1] + 1
    gap_stops = boundaries[1:]
    prefix = np.concatenate(([0], histogram.cumsum()))
    peak = int(histogram.argmax())
    best = None
    for width in EXPANSION_WIDTHS:
        left = min(max(0, peak - width // 2), RESIDUAL_BINS - width)
        right = left + width
        population = prefix[right] - prefix[left]
        for bits in range(1, 5):
            extra = width * ((1 << bits) - 1)
            if extra > max_change:
                break
            capacity = int((population * bits - EXPANDED_HEADER_BITS) // 8)
            if capacity <= 0 or (best and capacity <= best.capacity_bytes):
                continue
            starts = np.maximum(gap_starts, right)
            valid = np.flatnonzero(starts + extra <= gap_stops)
            if valid.size:
                gap = int(starts[valid[0]])
                best = Expansion(left + RESIDUAL_MIN, gap + RESIDUAL_MIN, width, bits, capacity)
    return best


def embed_expanded(wav, payload, max_change=128):
    """Embed in a band of residual values while bounding each sample change."""
    if not payload:
        raise ValueError("A nonempty payload is required")
    start, end, pcm, updated, residuals, eligible = _layout(wav, EXPANDED_HEADER_BITS)
    plan = _expansion_plan(residuals, eligible, max_change)
    capacity = plan.capacity_bytes if plan else 0
    if len(payload) > capacity:
        raise CapacityError(capacity)

    occupied_band = eligible & (residuals >= plan.left) & (residuals < plan.right)
    shift = eligible & (residuals >= plan.right) & (residuals < plan.gap)
    updated[shift] += plan.extra_bins
    scale = 1 << plan.bits_per_sample
    updated[occupied_band] += ((residuals[occupied_band] - plan.left) * (scale - 1)).astype(np.int16)

    saved = (pcm[:EXPANDED_HEADER_BITS] & 1).astype(np.uint8)
    bits = np.concatenate((saved, np.unpackbits(np.frombuffer(payload, dtype=np.uint8))))
    bits = np.pad(bits, (0, -bits.size % plan.bits_per_sample))
    weights = 1 << np.arange(plan.bits_per_sample - 1, -1, -1)
    symbols = (bits.reshape(-1, plan.bits_per_sample) @ weights).astype(np.int16)
    rows, channels = np.nonzero(occupied_band)
    updated[rows[:symbols.size], channels[:symbols.size]] += symbols

    header = EXPANDED_HEADER.pack(EXPANDED_MAGIC, plan.left, plan.gap, plan.width,
                                  plan.bits_per_sample, 0, len(payload), _checksum(wav, payload))
    pcm[:EXPANDED_HEADER_BITS] = (pcm[:EXPANDED_HEADER_BITS] & -2) | np.unpackbits(
        np.frombuffer(header, dtype=np.uint8))
    return wav[:start] + pcm.tobytes() + wav[end:], capacity


def extract_expanded(carrier):
    start, end, pcm, updated, residuals, eligible = _layout(carrier, EXPANDED_HEADER_BITS)
    header = np.packbits(pcm[:EXPANDED_HEADER_BITS] & 1).tobytes()
    magic, left, gap, width, bits_per_sample, flags, length, checksum = EXPANDED_HEADER.unpack(header)
    if magic != EXPANDED_MAGIC or flags or not length or width not in EXPANSION_WIDTHS:
        raise ValueError("Invalid expanded PCM carrier header")
    if not 1 <= bits_per_sample <= 4:
        raise ValueError("Invalid expanded PCM symbol width")
    scale = 1 << bits_per_sample
    right = left + width
    extra = width * (scale - 1)
    if extra > 1024 or not RESIDUAL_MIN <= left < right <= gap <= RESIDUAL_MAX + 1 - extra:
        raise ValueError("Invalid expanded PCM residual band")

    occupied_band = eligible & (residuals >= left) & (residuals < right + extra)
    offsets = residuals[occupied_band] - left
    symbols = offsets % scale
    bit_count = EXPANDED_HEADER_BITS + length * 8
    used_slots = (bit_count + bits_per_sample - 1) // bits_per_sample
    if symbols.size < used_slots or symbols[used_slots:].any():
        raise ValueError("Invalid expanded PCM payload length")
    shifts = np.arange(bits_per_sample - 1, -1, -1)
    bits = ((symbols[:used_slots, None] >> shifts) & 1).flatten().astype(np.uint8)
    if bits[bit_count:].any():
        raise ValueError("Invalid expanded PCM padding")
    payload = np.packbits(bits[EXPANDED_HEADER_BITS:bit_count]).tobytes()

    shift = eligible & (residuals >= right + extra) & (residuals < gap + extra)
    updated[shift] -= extra
    updated[occupied_band] -= (offsets - offsets // scale).astype(np.int16)
    pcm[:EXPANDED_HEADER_BITS] = (pcm[:EXPANDED_HEADER_BITS] & -2) | bits[:EXPANDED_HEADER_BITS]
    original = carrier[:start] + pcm.tobytes() + carrier[end:]
    if _checksum(original, payload) != checksum:
        raise ValueError("Expanded PCM carrier checksum mismatch")
    return original, payload
