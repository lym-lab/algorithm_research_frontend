"""CPU speech watermark baseline using quantization index modulation (QIM)."""

from __future__ import annotations

import binascii
import math
import os
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct

SAMPLE_RATE = 24_000
FRAME_SIZE = 960
MAX_SECONDS = 90
BIT_LENGTHS = (8, 32)
DEFAULT_STRENGTH = 0.28
MIN_STRENGTH = 0.20
MAX_STRENGTH = 0.85
MARKER = "11010011"

# At 24 kHz and N=960, DCT bin k is centered at about k * 12.5 Hz.
# Split neighboring bins into two carrier groups so smooth EQ tends to
# affect both groups similarly. Two separate bands carry two bits per frame.
BANDS = ((slice(36, 116, 2), slice(37, 116, 2)),
         (slice(116, 228, 2), slice(117, 228, 2)))
ENERGY_FLOOR = 3e-4
MAX_LOG_RATIO = 1.5
MIN_VOTE = 0.30


def _read_wav(path: str | Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (
                SAMPLE_RATE, 1, 2
            ):
                raise ValueError("音频须为 24 kHz、单声道、16 位 PCM WAV。")
            count = source.getnframes()
            if count == 0 or count > MAX_SECONDS * SAMPLE_RATE:
                raise ValueError(f"音频时长须大于 0 秒且不超过 {MAX_SECONDS} 秒。")
            raw = source.readframes(count)
            if len(raw) != 2 * count:
                raise ValueError("WAV 数据长度与文件头不符。")
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取未压缩 PCM WAV。") from exc
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0


def _write_wav(path: str | Path, samples: np.ndarray) -> None:
    destination = Path(path)
    pcm = np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2")
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".wav", delete=False) as temp:
        try:
            with wave.open(temp, "wb") as output:
                output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                output.writeframes(pcm.tobytes())
            temp.close()
            os.replace(temp.name, destination)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def _validate_strength(strength: float) -> float:
    if (
        isinstance(strength, bool)
        or not isinstance(strength, (int, float))
        or not MIN_STRENGTH <= strength <= MAX_STRENGTH
    ):
        raise ValueError(f"量化步长须介于 {MIN_STRENGTH} 和 {MAX_STRENGTH} 之间。")
    return float(strength)


def _packet(bits: str) -> np.ndarray:
    crc = binascii.crc_hqx(bytes([len(bits)]) + int(bits, 2).to_bytes(len(bits) // 8, "big"), 0xFFFF)
    checksum = format(crc, "016b")[-8:]
    return np.fromiter((int(bit) for bit in MARKER + bits + checksum), dtype=np.int8)


def _frames(samples: np.ndarray, packet_size: int) -> tuple[np.ndarray, np.ndarray]:
    count = len(samples) // FRAME_SIZE
    if count * len(BANDS) < packet_size:
        minimum = math.ceil(packet_size / len(BANDS)) * FRAME_SIZE / SAMPLE_RATE
        raise ValueError(f"该载荷至少需要 {minimum:.2f} 秒的音频，建议使用至少 3 秒的清晰语音。")
    frames = samples[:count * FRAME_SIZE].reshape(count, FRAME_SIZE)
    positions = np.arange(count * len(BANDS)).reshape(count, len(BANDS)) % packet_size
    return dct(frames, axis=1, norm="ortho"), positions


def _carrier(coefficients: np.ndarray, group_a: slice, group_b: slice):
    first = coefficients[:, group_a]
    second = coefficients[:, group_b]
    energy_a = np.sum(first ** 2, axis=1)
    energy_b = np.sum(second ** 2, axis=1)
    ratio = 0.5 * np.log(np.maximum(energy_a, 1e-20) / np.maximum(energy_b, 1e-20))
    usable = (
        (energy_a >= ENERGY_FLOOR)
        & (energy_b >= ENERGY_FLOOR)
        & (np.abs(ratio) <= MAX_LOG_RATIO)
    )
    return first, second, energy_a, energy_b, ratio, usable


def _decode(samples: np.ndarray, bit_length: int, strength: float) -> dict:
    packet_size = len(MARKER) + bit_length + 8
    coefficients, positions = _frames(samples, packet_size)
    totals = np.zeros(packet_size, dtype=np.float64)
    weight_sums = np.zeros(packet_size, dtype=np.float64)
    counts = np.zeros(packet_size, dtype=np.int64)
    for band_index, (group_a, group_b) in enumerate(BANDS):
        _, _, energy_a, energy_b, ratio, usable = _carrier(coefficients, group_a, group_b)
        slot = positions[usable, band_index]
        # Lower-energy carriers are more easily masked by additive noise.
        reliability = np.sqrt(np.minimum(energy_a[usable], energy_b[usable]))
        votes = np.cos(np.pi * ratio[usable] / strength)
        np.add.at(totals, slot, reliability * votes)
        np.add.at(weight_sums, slot, reliability)
        np.add.at(counts, slot, 1)

    recovered = "".join("1" if value < 0 else "0" for value in totals)
    bits = recovered[len(MARKER):len(MARKER) + bit_length]
    agreement = np.abs(totals) / np.maximum(weight_sums, 1e-20)
    marker_match = recovered.startswith(MARKER)
    expected_checksum = "".join(str(bit) for bit in _packet(bits)[-8:])
    checksum_match = recovered[-8:] == expected_checksum
    fully_observed = bool(np.all(counts > 0))
    low_vote = bool(np.any(agreement < MIN_VOTE))
    payload_reliable = (counts > 0) & (agreement >= MIN_VOTE)
    payload_reliable = payload_reliable[len(MARKER):len(MARKER) + bit_length]
    decoded_bits = "".join(bit if reliable else "?" for bit, reliable in zip(bits, payload_reliable))
    valid = marker_match and checksum_match and fully_observed and not low_vote
    return {
        "algorithm": "cpu_dct_qim",
        "watermark": bits if valid else None,
        "candidate_bits": bits,
        "decoded_bits": decoded_bits,
        "bit_length": bit_length,
        "valid": valid,
        "marker_match": marker_match,
        "checksum_match": checksum_match,
        "observed_slots": int(np.count_nonzero(counts)),
        "packet_slots": packet_size,
        "minimum_votes_per_slot": int(counts.min()),
        "mean_vote_agreement": round(float(agreement.mean()), 4),
        "minimum_vote_agreement": round(float(agreement.min()), 4),
        "strength": strength,
    }


def embed(
    input_path: str | Path,
    output_path: str | Path,
    watermark: str,
    *,
    strength: float = DEFAULT_STRENGTH,
) -> dict:
    """Embed an 8- or 32-bit payload and verify the saved PCM before publishing it."""
    if not isinstance(watermark, str) or not re.fullmatch(r"(?:[01]{8}|[01]{32})", watermark):
        raise ValueError("水印必须是恰好 8 位或 32 位的二进制字符串。")
    strength = _validate_strength(strength)
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("输入和输出必须使用不同的路径。")
    samples = _read_wav(input_path)
    packet = _packet(watermark)
    coefficients, positions = _frames(samples, len(packet))
    carrier_count = 0

    for band_index, (group_a, group_b) in enumerate(BANDS):
        first, second, energy_a, energy_b, ratio, usable = _carrier(coefficients, group_a, group_b)
        desired = packet[positions[:, band_index]]
        quantized = strength * (2.0 * np.rint((ratio / strength - desired) / 2.0) + desired)
        # Preserve carrier-band energy while enforcing the new RMS ratio.
        share_a = 1.0 / (1.0 + np.exp(-2.0 * quantized[usable]))
        total = energy_a[usable] + energy_b[usable]
        first[usable] *= np.sqrt(total * share_a / energy_a[usable])[:, None]
        second[usable] *= np.sqrt(total * (1.0 - share_a) / energy_b[usable])[:, None]
        carrier_count += int(usable.sum())

    result = samples.copy()
    filtered_length = len(coefficients) * FRAME_SIZE
    result[:filtered_length] = idct(coefficients, axis=1, norm="ortho").ravel()
    peak = float(np.max(np.abs(result)))
    gain = min(1.0, 32767.0 / 32768.0 / max(peak, 1e-10))
    result *= gain

    # Publish only the exact PCM16 file that passed independent extraction.
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".a046-verify-") as directory:
        candidate = Path(directory) / "candidate.wav"
        _write_wav(candidate, result)
        saved = _read_wav(candidate)
        if len(saved) != len(samples):
            raise ValueError("保存的 WAV 与输入音频采样点数不一致。")
        verified = _decode(saved, len(watermark), strength)
        if not verified["valid"] or verified["watermark"] != watermark:
            raise ValueError("保存后的 WAV 水印校验失败：有效语音载体不足，建议延长录音或使用较短的水印。")
        os.replace(candidate, destination)
    return {
        **verified,
        "output_path": str(output_path),
        "pcm16_verified": True,
        "duration_seconds": round(len(samples) / SAMPLE_RATE, 4),
        "sample_count": len(samples),
        "used_carriers": carrier_count,
        "peak_gain": round(gain, 6),
    }


def extract(
    input_path: str | Path,
    bit_length: int = 8,
    *,
    strength: float = DEFAULT_STRENGTH,
) -> dict:
    """Decode from the WAV alone and return the packet validation result."""
    if type(bit_length) is not int or bit_length not in BIT_LENGTHS:
        raise ValueError("水印长度须为 8 或 32。")
    return _decode(_read_wav(input_path), bit_length, _validate_strength(strength))
