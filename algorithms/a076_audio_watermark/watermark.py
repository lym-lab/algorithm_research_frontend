"""A076 phase one: embed and recover a watermark from aligned PCM WAVs."""

import argparse
from pathlib import Path
import wave

import numpy as np


SAMPLE_RATE = 44_100
SEGMENTS = 128
BITS_PER_SEGMENT = 32
WATERMARK_LENGTH = SEGMENTS * BITS_PER_SEGMENT
STRENGTH = 0.002


def read_wav(path):
    with wave.open(str(path), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (
            1, 2, SAMPLE_RATE
        ):
            raise ValueError("需要 44.1 kHz、16 位、单声道 PCM WAV")
        data = source.readframes(source.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(float) / 32768


def write_wav(path, signal):
    samples = np.clip(np.rint(signal * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())


def read_bits(path):
    bit_string = "".join(path.read_text(encoding="ascii").split())
    if len(bit_string) != WATERMARK_LENGTH or set(bit_string) - {"0", "1"}:
        raise ValueError("水印文本需要恰好 4096 个 0 或 1，可用换行分隔")
    return np.array(list(bit_string), dtype=np.uint8)


def write_bits(path, bits):
    grid = bits.reshape(64, 64)
    path.write_text("\n".join("".join(map(str, row)) for row in grid) + "\n", encoding="ascii")


def chaotic_mask():
    """Generate the binary mask using the map in equations (3)–(4)."""
    state, control, threshold = 0.37123, 0.217, 0.5
    mask = np.empty(WATERMARK_LENGTH, dtype=np.uint8)
    for index in range(WATERMARK_LENGTH):
        state = min(state, 1 - state)
        if state <= control:
            state /= control
        else:
            state = (state - control) / (0.5 - control)
        mask[index] = state > threshold
    return mask


def graph_basis():
    """Use a 32-vertex path graph for each row of approximation coefficients."""
    size = BITS_PER_SEGMENT
    adjacency = np.eye(size, k=1) + np.eye(size, k=-1)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    return np.linalg.eigh(laplacian)[1]


def segment_length(signal):
    # Three Haar levels divide the length by eight. Use 32 columns for the SVD.
    multiple = 8 * BITS_PER_SEGMENT
    length = len(signal) // SEGMENTS // multiple * multiple
    if length < multiple * BITS_PER_SEGMENT:
        raise ValueError("音频至少需要 1,048,576 个采样点，约 23.8 秒")
    return length


def transform(segment, basis):
    approximation = segment
    details = []
    for _ in range(3):
        even = approximation[::2]
        odd = approximation[1::2]
        details.append((even - odd) / np.sqrt(2))
        approximation = (even + odd) / np.sqrt(2)
    graph_coefficients = approximation.reshape(-1, BITS_PER_SEGMENT) @ basis
    return graph_coefficients, details


def inverse_transform(coefficients, details, basis):
    approximation = (coefficients @ basis.T).ravel()
    for detail in reversed(details):
        restored = np.empty(2 * len(detail))
        restored[::2] = (approximation + detail) / np.sqrt(2)
        restored[1::2] = (approximation - detail) / np.sqrt(2)
        approximation = restored
    return approximation


def embed(original, bits):
    length = segment_length(original)
    basis = graph_basis()
    encrypted = (bits ^ chaotic_mask()).reshape(SEGMENTS, BITS_PER_SEGMENT)
    output = original.copy()
    for index, segment_bits in enumerate(encrypted):
        span = slice(index * length, (index + 1) * length)
        coefficients, details = transform(original[span], basis)
        left, singular_values, right = np.linalg.svd(coefficients, full_matrices=False)
        # Space the target values so their sorted SVD positions remain stable.
        # Each reference value is computed again from the original during extraction.
        target = singular_values + STRENGTH * (
            2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1) + segment_bits
        )
        output[span] = inverse_transform((left * target) @ right, details, basis)
    if np.max(np.abs(output)) >= 1:
        raise ValueError("带水印信号超出 PCM 范围。请降低原始音频峰值后重试")
    return output


def extract(original, marked):
    if original.shape != marked.shape:
        raise ValueError("第一阶段要求两份 WAV 等长并按原始采样位置对齐")
    length = segment_length(original)
    basis = graph_basis()
    bits = np.empty((SEGMENTS, BITS_PER_SEGMENT), dtype=np.uint8)
    reference_spacing = 2 * np.arange(BITS_PER_SEGMENT - 1, -1, -1)
    for index in range(SEGMENTS):
        span = slice(index * length, (index + 1) * length)
        clean, _ = transform(original[span], basis)
        embedded, _ = transform(marked[span], basis)
        clean_values = np.linalg.svd(clean, compute_uv=False)
        marked_values = np.linalg.svd(embedded, compute_uv=False)
        delta = (marked_values - clean_values) / STRENGTH - reference_spacing
        bits[index] = delta >= 0.5
    return bits.ravel() ^ chaotic_mask()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    embedding = commands.add_parser("embed")
    embedding.add_argument("original", type=Path)
    embedding.add_argument("watermark", type=Path)
    embedding.add_argument("output", type=Path)
    extraction = commands.add_parser("extract")
    extraction.add_argument("original", type=Path)
    extraction.add_argument("marked", type=Path)
    extraction.add_argument("output", type=Path)
    extraction.add_argument("--expected", type=Path, help="仅用于计算误码率")
    args = parser.parse_args()
    try:
        original = read_wav(args.original)
        if args.command == "embed":
            write_wav(args.output, embed(original, read_bits(args.watermark)))
        else:
            bits = extract(original, read_wav(args.marked))
            write_bits(args.output, bits)
            if args.expected:
                errors = np.count_nonzero(bits != read_bits(args.expected))
                print(f"BER: {errors}/{len(bits)} = {errors / len(bits):.4%}")
    except (OSError, ValueError, wave.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
