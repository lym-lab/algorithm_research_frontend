"""Stage two prototype. FFT correlation searches every sample-aligned window."""

import argparse
import json
from pathlib import Path

import numpy as np

from watermark import (
    BITS_PER_SEGMENT, SEGMENTS, STRENGTH, WATERMARK_LENGTH,
    chaotic_mask, graph_basis, read_bits, read_wav, segment_length,
    transform, write_bits,
)


def m_sequence(seed, offset=0):
    """Equation (7), G(x) = x^13 + x^4 + x^3 + x + 1."""
    sequence = np.zeros(WATERMARK_LENGTH, dtype=np.uint8)
    sequence[offset:offset + 13] = seed
    for start in range(offset - 1, -1, -1):
        sequence[start] = (
            sequence[start + 13] ^ sequence[start + 12]
            ^ sequence[start + 10] ^ sequence[start + 9]
        )
    for start in range(offset, WATERMARK_LENGTH - 13):
        sequence[start + 13] = (
            sequence[start] ^ sequence[start + 12]
            ^ sequence[start + 10] ^ sequence[start + 9]
        )
    return sequence


def recover(original, attacked, key, diagnostics=None, residual_tolerance=0.1):
    if diagnostics is not None:
        diagnostics.update(correlation_candidates=[], matches=[], direct_bits=0)
    length = segment_length(original)
    if len(attacked) < length:
        raise ValueError("剩余音频短于一个完整嵌入段，无法恢复")
    basis = graph_basis()
    fft_length = 1 << (len(attacked) + length - 2).bit_length()
    audio_fft = np.fft.rfft(attacked, fft_length)
    cumulative = np.r_[0.0, np.cumsum(attacked)]
    squares = np.r_[0.0, np.cumsum(attacked ** 2)]
    count = len(attacked) - length + 1
    energy = squares[length:] - squares[:-length]
    energy -= (cumulative[length:] - cumulative[:-length]) ** 2 / length
    extracted = np.zeros(WATERMARK_LENGTH, dtype=np.uint8)
    known = np.zeros(WATERMARK_LENGTH, dtype=bool)
    matches = []
    for index in range(SEGMENTS):
        clean = original[index * length:(index + 1) * length]
        centered = clean - clean.mean()
        correlation = np.fft.irfft(
            audio_fft * np.fft.rfft(centered[::-1], fft_length), fft_length
        )[length - 1:length - 1 + count]
        denominator = np.sqrt(np.maximum(energy, 0) * np.sum(centered ** 2))
        scores = np.divide(correlation, denominator, out=np.zeros(count), where=denominator > 1e-12)
        position = int(np.argmax(scores))
        if diagnostics is not None:
            diagnostics['correlation_candidates'].append({'segment': index, 'sample': position, 'correlation': float(scores[position])})
        if scores[position] < 0.98:
            continue
        coefficients, _ = transform(clean, basis)
        marked_coefficients, _ = transform(attacked[position:position + length], basis)
        delta = (
            np.linalg.svd(marked_coefficients, compute_uv=False)
            - np.linalg.svd(coefficients, compute_uv=False)
        ) / STRENGTH - 2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1)
        if np.max(np.minimum(np.abs(delta), np.abs(delta - 1))) > residual_tolerance:
            continue
        span = slice(index * BITS_PER_SEGMENT, (index + 1) * BITS_PER_SEGMENT)
        extracted[span] = delta >= 0.5
        known[span] = True
        matches.append({"segment": index, "sample": position, "correlation": float(scores[position])})
    if diagnostics is not None:
        diagnostics.update(matches=matches, direct_bits=int(known.sum()))
    if not matches:
        raise ValueError("没有找到达到阈值的完整音频段")
    # Each intact 32-bit segment supplies a 13-bit LFSR seed. Select the candidate
    # most consistent with all extracted bits, without reading the original logo.
    best = None
    best_errors = WATERMARK_LENGTH
    for match in matches:
        start = match["segment"] * BITS_PER_SEGMENT
        seed = extracted[start:start + 13] ^ key[start:start + 13]
        if not np.any(seed):
            continue
        candidate = m_sequence(seed, start) ^ key
        errors = int(np.count_nonzero(candidate[known] != extracted[known]))
        if errors < best_errors:
            best, best_errors = candidate, errors
        if errors == 0:
            break
    if best is None or best_errors != 0:
        raise ValueError("残留位与 m 序列恢复不一致，本版要求无误码的残留段")
    return best ^ chaotic_mask(), matches, int(known.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    key_command = sub.add_parser("key")
    key_command.add_argument("watermark", type=Path)
    key_command.add_argument("output", type=Path)
    extraction = sub.add_parser("extract")
    extraction.add_argument("original", type=Path)
    extraction.add_argument("attacked", type=Path)
    extraction.add_argument("key", type=Path)
    extraction.add_argument("output", type=Path)
    extraction.add_argument("--expected", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "key":
            sequence = m_sequence(np.ones(13, dtype=np.uint8))
            write_bits(args.output, read_bits(args.watermark) ^ chaotic_mask() ^ sequence)
            return
        bits, matches, known = recover(
            read_wav(args.original), read_wav(args.attacked), read_bits(args.key)
        )
        write_bits(args.output, bits)
        result = {"matched_segments": len(matches), "extracted_bits": known, "matches": matches}
        if args.expected:
            errors = int(np.count_nonzero(bits != read_bits(args.expected)))
            result.update(errors=errors, ber=errors / WATERMARK_LENGTH)
        args.output.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "matches"}))
    except (OSError, ValueError) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()
