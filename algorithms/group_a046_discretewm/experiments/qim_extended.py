"""Offline DCT-QIM packet-width experiment. The frozen production module is untouched."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import idct

from watermark import baseline

PAYLOAD_LENGTHS = (16, 24, 40, 64)


def embed(source, destination, bits, strength):
    if len(bits) not in PAYLOAD_LENGTHS or set(bits) - {"0", "1"}:
        raise ValueError("Experimental payload length must be 16, 24, 40 or 64 bits.")
    samples = baseline._read_wav(source)
    packet = baseline._packet(bits)
    coefficients, positions = baseline._frames(samples, len(packet))
    used = 0
    # Deliberately mirrors the frozen QIM carrier rule. This isolates the effect
    # of packet width while leaving production validation and public behavior fixed.
    for band, (even, odd) in enumerate(baseline.BANDS):
        first, second, energy_a, energy_b, ratio, usable = baseline._carrier(coefficients, even, odd)
        desired = packet[positions[:, band]]
        desired_ratio = strength * (2 * np.rint((ratio / strength - desired) / 2) + desired)
        share_a = 1 / (1 + np.exp(-2 * desired_ratio[usable]))
        total = energy_a[usable] + energy_b[usable]
        first[usable] *= np.sqrt(total * share_a / energy_a[usable])[:, None]
        second[usable] *= np.sqrt(total * (1 - share_a) / energy_b[usable])[:, None]
        used += int(usable.sum())
    marked = samples.copy()
    count = len(coefficients) * baseline.FRAME_SIZE
    marked[:count] = idct(coefficients, axis=1, norm="ortho").ravel()
    marked *= min(1.0, (32767 / 32768) / max(float(np.max(np.abs(marked))), 1e-10))

    with tempfile.TemporaryDirectory(dir=Path(destination).parent, prefix=".a046-extra-width-") as work:
        candidate = Path(work) / "candidate.wav"
        baseline._write_wav(candidate, marked)
        saved = baseline._read_wav(candidate)
        verified = baseline._decode(saved, len(bits), strength)
        if len(saved) != len(samples) or verified["watermark"] != bits or not verified["valid"]:
            raise ValueError("保存后的 WAV 水印校验失败：有效语音载体不足。")
        os.replace(candidate, destination)
    return {"used_carriers": used, "pcm16_verified": True}


def extract(source, length, strength):
    if length not in PAYLOAD_LENGTHS:
        raise ValueError("Unsupported experimental payload width.")
    result = baseline._decode(baseline._read_wav(source), length, strength)
    return {**result, "verified_watermark": result["watermark"], "watermark": result["decoded_bits"]}
