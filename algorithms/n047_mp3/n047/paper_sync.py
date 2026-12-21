"""Experimental frame-coordinate synchronization with erasure correction."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from reedsolo import RSCodec, ReedSolomonError
import numpy as np

from .mp3 import MP3Error, frames, stream_bounds
from .paper import (
    audio_frames, calibrate, canonical_codes, compare_frames, decode_features, encode_features,
    huffman_lengths, main_data_begin, recompress,
)
from .watermark import bit_value, put_bit, suspect_intervals


PROFILE = 'n047-region2-sync-rs-v3'
WINDOW = 144
ENERGY_THRESHOLD = 0.35
PARITY_BYTES = 128
BLOCK_DATA_BYTES = 255 - PARITY_BYTES
RESERVOIR_TOLERANCE = 24
GRANULE_SHIFTS = (0, -1, 1, -2, 2)


@dataclass(frozen=True)
class Recovery:
    data: bytes
    method: str
    observed_bits: int
    erasure_bytes: int
    corrected_bytes: int
    granule_shift: int | None


def pack_payload(bits):
    padded = bits + '0' * ((-len(bits)) % 8)
    return int(padded, 2).to_bytes(len(padded) // 8, 'big')


def encode_with_parity(payload):
    codec = RSCodec(PARITY_BYTES)
    return bytes(codec.encode(payload))


def recover_payload(bits, key, method, shift=None):
    size = key['payload_bytes']
    expected = size + ((size + BLOCK_DATA_BYTES - 1) // BLOCK_DATA_BYTES) * PARITY_BYTES
    if len(bits) != expected * 8:
        return None
    packet = bytearray(expected)
    lost = []
    for index in range(expected):
        symbol = bits[8 * index:8 * index + 8]
        if None in symbol:
            lost.append(index)
        for bit in symbol:
            packet[index] = (packet[index] << 1) + (bit or 0)
    codec = RSCodec(PARITY_BYTES)
    try:
        restored, _, corrected = codec.decode(packet, erase_pos=lost.copy())
    except ReedSolomonError:
        return None
    if len(restored) != size or sha256(restored).hexdigest() != key['payload_sha256']:
        return None
    return Recovery(bytes(restored), method, sum(bit is not None for bit in bits),
                    len(lost), len(corrected), shift)


def coordinates(data, selected):
    start, _ = stream_bounds(data)
    relative = set(selected)
    addresses = {}
    for index, frame in enumerate(audio_frames(data, region2_details=True)):
        for (slot, line), item in frame.region2.items():
            logical = item.logical_sign_bit
            physical = 8 * (frame.main_byte_offsets[logical // 8] - start) + logical % 8
            if physical in relative:
                addresses[physical] = (index, slot, line)
    return [addresses[position] for position in selected]


def run_ffmpeg(ffmpeg, *args, pcm=None):
    try:
        return subprocess.run([ffmpeg, '-v', 'error', '-xerror', *map(str, args)],
                              capture_output=True, input=pcm, check=True, timeout=180).stdout
    except subprocess.CalledProcessError as error:
        raise MP3Error(error.stderr.decode(errors='replace').strip()) from error


def decoded(path, channels, ffmpeg):
    # A seekable input is needed to apply both encoder delay and end padding.
    raw = run_ffmpeg(ffmpeg, '-i', path, '-f', 'f32le', '-')
    return np.frombuffer(raw, dtype='<f4').reshape(-1, channels)


def envelope(pcm):
    size = len(pcm) // WINDOW
    windows = pcm[:size * WINDOW].reshape(size, WINDOW * pcm.shape[1])
    return np.sqrt(np.mean(windows.astype(float) ** 2, axis=1))


def distance(left, right):
    # Suppress small quantization differences in quiet passages.
    return np.abs(left - right) / np.maximum(0.001, np.maximum(left, right))


def estimate_cut(pcm, key):
    """Single insertion/deletion, minimizing prefix + suffix envelope error."""
    overlap = min(len(pcm), key['samples']) // WINDOW
    if not overlap:
        raise MP3Error('没有可供同步的重叠音频')
    head = np.asarray(key['head_rms'][:overlap])
    tail = np.asarray(key['tail_rms'][:overlap])
    before = distance(head, envelope(pcm[:overlap * WINDOW]))
    after = distance(tail, envelope(pcm[-overlap * WINDOW:][::-1]))
    costs = np.r_[0, before.cumsum()] + np.r_[0, after.cumsum()][::-1]
    return int(np.argmin(costs)) * WINDOW


def estimate_padding(pcm, key, cut):
    """Estimate excess trailing samples using intact suffix windows only."""
    size = (min(len(pcm), key['samples']) - cut) // WINDOW - 5
    if size < 16:
        return 0
    ref = np.asarray(key['tail_rms'][:size])
    suffix = pcm[-(size+1)*WINDOW:][::-1].astype(float)
    energy = np.r_[0, (suffix ** 2).mean(axis=1).cumsum()]
    scores = []
    for offset in range(WINDOW):
        rms = np.sqrt(np.diff(energy[offset:offset+size*WINDOW+1:WINDOW]) / WINDOW)
        scores.append(distance(ref, rms).mean())
    best = int(np.argmin(scores))
    return best if scores[best] < 0.5 * scores[0] else 0


def align_edit(pcm, key, folder, ffmpeg):
    cut = estimate_cut(pcm, key)
    padding = estimate_padding(pcm, key, cut)
    if padding and len(pcm) - padding == key['samples']:
        padding = 0
    if padding:
        pcm = pcm[:-padding]
        cut = estimate_cut(pcm, key)
    delta = len(pcm) - key['samples']
    if delta > 0:
        aligned = np.concatenate((pcm[:cut], pcm[cut+delta:]))
    else:
        aligned = np.concatenate((pcm[:cut], np.zeros((-delta, key['channels']), '<f4'), pcm[cut:]))
    path = folder / 'realigned.mp3'
    run_ffmpeg(ffmpeg, '-f', 'f32le', '-ar', key['sample_rate'], '-ac', key['channels'],
               '-i', '-', '-c:a', 'libmp3lame', '-b:a', f"{key['bitrate']}k", path,
               pcm=aligned.astype('<f4', copy=False).tobytes())
    return cut, padding, path.read_bytes()


def embed(source, output, ffmpeg='ffmpeg', *, preferred_magnitude=2):
    """Embed a region-2 payload, then cache a same-profile benign encode."""
    if preferred_magnitude not in (2, 4):
        raise MP3Error('实验幅值仅支持 2 或 4')
    data = Path(source).read_bytes()
    with TemporaryDirectory(prefix='n047-sync-') as scratch:
        original_recode = Path(scratch) / 'original-recode.mp3'
        marked = Path(scratch) / 'marked.mp3'
        marked_recode = Path(scratch) / 'marked-recode.mp3'
        recompress(source, original_recode, ffmpeg)
        calibration = calibrate(data, original_recode.read_bytes(), preferred_magnitude=preferred_magnitude)
        features = calibration.original_features
        lengths = huffman_lengths(features)
        payload_bits = encode_features(features, canonical_codes(lengths))
        payload = pack_payload(payload_bits)
        coded = encode_with_parity(payload)
        # Keep each RS symbol in one frame, spread consecutive symbols across frames.
        groups = [[sites[i:i+8] for i in range(0, len(sites)-7, 8)]
                  for sites in calibration.candidate_sites]
        symbols = (group for stripe in zip_longest(*groups) for group in stripe if group)
        selected = [position for group, _ in zip(symbols, coded) for position in group]
        if len(selected) != len(coded) * 8:
            raise MP3Error(f'校准后的 region2 容量不足：可用 {len(selected)} 位，纠错负载需要 {len(coded) * 8} 位')
        start, _ = stream_bounds(data)
        protected = bytearray(data)
        for index, position in enumerate(selected):
            put_bit(protected, start * 8 + position, bit_value(coded, index))
        marked.write_bytes(protected)
        recompress(marked, marked_recode, ffmpeg)
        baseline = main_data_begin(marked_recode.read_bytes())
        pcm = decoded(marked_recode, next(audio_frames(data)).channels, ffmpeg)

    first = next(audio_frames(data))
    key = {
        'profile': PROFILE,
        'positions': selected,
        'coordinates': coordinates(data, selected),
        'payload_bytes': len(payload),
        'payload_bits': len(payload_bits),
        'payload_sha256': sha256(payload).hexdigest(),
        'feature_count': len(features),
        'code_lengths': lengths,
        'sample_rate': first.rate,
        'channels': first.channels,
        'bitrate': first.bitrate,
        'benign_reencode_features': baseline,
        'thresholds': [abs(a - b) for a, b in zip(features, calibration.recompressed_features)],
        'samples': len(pcm),
        'head_rms': envelope(pcm).round(7).tolist(),
        'tail_rms': envelope(pcm[::-1]).round(7).tolist(),
    }
    with Path(output).open('xb') as stream:
        stream.write(protected)
    return key


def read_coordinates(candidate, addresses, shift):
    channels = candidate[0].channels
    for frame, slot, line in addresses:
        frame_delta, granule = divmod(slot // channels + shift, 2)
        index = frame + frame_delta
        yield (candidate[index].long_signs.get((granule * channels + slot % channels, line))
               if 0 <= index < len(candidate) else None)


def synchronized_payload(data, candidate, key):
    start, end = stream_bounds(data)
    physical = [
        bit_value(data, start * 8 + position) if 0 <= position < (end - start) * 8 else None
        for position in key['positions']
    ]
    original = recover_payload(physical, key, 'physical_bits')
    if original is not None:
        return original
    for shift in GRANULE_SHIFTS:
        observed = list(read_coordinates(candidate, key['coordinates'], shift))
        restored = recover_payload(observed, key, 'spectral_coordinates', shift)
        if restored is not None:
            return restored
    return None


def detect(data, key, *, same_encoder_profile=False, tolerance=RESERVOIR_TOLERANCE, ffmpeg='ffmpeg'):
    if key.get('profile') != PROFILE or tolerance < 0:
        raise MP3Error('重同步密钥版本或容差不支持')
    candidate = [frame for frame in frames(data, long_signs=True) if not frame.info]
    if not candidate or (candidate[0].rate, candidate[0].channels) != (key['sample_rate'], key['channels']):
        return {'status': 'unverified', 'reason': 'audio_format_mismatch'}
    profile_ok = same_encoder_profile and all(frame.bitrate == key['bitrate'] for frame in candidate)
    delta = 0
    if profile_ok:
        with TemporaryDirectory(prefix='n047-align-') as scratch:
            folder = Path(scratch)
            path = folder / 'candidate.mp3'
            path.write_bytes(data)
            pcm = decoded(path, key['channels'], ffmpeg)
            delta = len(pcm) - key['samples']
            if delta:
                cut, padding, aligned = align_edit(pcm, key, folder, ffmpeg)
                delta -= padding
                mapped = [frame for frame in frames(aligned, long_signs=True) if not frame.info]
                recovery = synchronized_payload(aligned, mapped, key)
    if not delta:
        recovery = synchronized_payload(data, candidate, key)
    if recovery is None:
        return {'status': 'unverified', 'reason': 'watermark_recovery_failed', 'frames': len(candidate)}
    payload = ''.join(f'{octet:08b}' for octet in recovery.data)[:key['payload_bits']]
    codes = canonical_codes({int(symbol): length for symbol, length in key['code_lengths'].items()})
    reference = decode_features(payload, codes, key['feature_count'])
    observed = [frame.main_data_begin for frame in candidate]
    compared = min(len(reference), len(observed))
    ber = sum((x ^ y).bit_count() for x, y in zip(reference, observed)) / (9 * compared)
    result = {
        'watermark_recovered': True, 'recovery': recovery.method,
        'granule_shift': recovery.granule_shift, 'observed_bits': recovery.observed_bits,
        'erasure_bytes': recovery.erasure_bytes, 'corrected_bytes': recovery.corrected_bytes,
        'frames': len(observed), 'reference_frames': len(reference),
        'feature_ber': ber, 'ber_compared_frames': compared,
    }
    if delta:
        return {**result, 'status': 'changed', 'basis': 'pcm_length_resynchronized',
                'edit': 'insertion' if delta > 0 else 'deletion',
                'time_axis': 'candidate' if delta > 0 else 'reference',
                'sample_delta': delta, 'trailing_samples_trimmed': padding,
                'intervals': [{'start_s': round(cut / key['sample_rate'], 6),
                               'end_s': round((cut + abs(delta)) / key['sample_rate'], 6)}]}
    if reference == observed and recovery.method == 'physical_bits':
        if recovery.corrected_bytes:
            return {**result, 'status': 'changed', 'basis': 'physical_carrier_changes'}
        return {**result, 'status': 'intact', 'basis': 'original_feature_vector', 'intervals': []}

    baseline = key['benign_reencode_features']
    if not profile_ok:
        return {**result, 'status': 'unverified', 'reason': 'reencode_profile_required'}
    residual = [abs(expected - actual) for expected, actual in zip(baseline, observed)]
    suspect = [index for index, delta in enumerate(residual) if delta > tolerance]
    equality = compare_frames(reference, observed, key['thresholds'], key['sample_rate'])
    # Reservoir changes propagate beyond a local edit. Evaluate the enrolled
    # energy envelope independently in non-overlapping 1152-sample PCM blocks.
    energy = distance(np.asarray(key['head_rms']), envelope(pcm))
    blocks = np.flatnonzero(np.sum(np.pad(energy > ENERGY_THRESHOLD,
                               (0, (-len(energy)) % 8)).reshape(-1, 8), axis=1) >= 4).tolist()
    intervals = suspect_intervals(blocks, key['sample_rate'])
    for interval in intervals:
        interval['end_s'] = min(interval['end_s'], round(len(pcm) / key['sample_rate'], 6))
    return {
        **result, 'status': 'changed' if blocks else 'intact',
        'basis': 'recovered_watermark_and_rms', 'residual_tolerance_bytes': tolerance,
        'compared_reencode_frames': len(residual), 'unclassified_frames': abs(len(observed) - len(baseline)),
        'reservoir_outliers': len(suspect), 'time_axis': 'decoded_pcm',
        'algorithm2_suspect_frames': equality['suspect_frames'],
        'algorithm2_compared_frames': equality['compared_frames'],
        'suspect_pcm_blocks': len(blocks), 'intervals': intervals,
    }


def main():
    parser = argparse.ArgumentParser(prog='python -m n047.paper_sync')
    sub = parser.add_subparsers(dest='action', required=True)
    add = sub.add_parser('protect', help='Embed and make a same-profile calibration key')
    add.add_argument('input', type=Path)
    add.add_argument('output', type=Path)
    add.add_argument('key', type=Path)
    add.add_argument('--preferred-magnitude', type=int, choices=(2,4), default=2)
    add.add_argument('--normalize-input', action='store_true', help='Use a gapless-tagged MP3 pre-encode')
    check = sub.add_parser('detect')
    check.add_argument('input', type=Path)
    check.add_argument('key', type=Path)
    check.add_argument('--same-encoder-profile', action='store_true')
    check.add_argument('--tolerance', type=int, default=RESERVOIR_TOLERANCE)
    args = parser.parse_args()
    try:
        if args.action == 'protect':
            if args.output.exists() or args.key.exists() or args.output.resolve() == args.key.resolve():
                raise MP3Error('请指定两个不同的新输出路径')
            with TemporaryDirectory(prefix='n047-sync-normalize-') as directory:
                source = args.input
                if args.normalize_input:
                    source = Path(directory) / 'prepared.mp3'
                    recompress(args.input, source)
                key = embed(source, args.output, preferred_magnitude=args.preferred_magnitude)
            try:
                with args.key.open('x', encoding='utf-8') as stream:
                    json.dump(key, stream, separators=(',', ':'))
            except OSError:
                args.output.unlink(missing_ok=True)
                raise
            result = {
                'profile': PROFILE, 'frames': key['feature_count'],
                'payload_bits': key['payload_bits'], 'protected_carrier_bits': len(key['positions']),
                'normalized_input': args.normalize_input,
            }
        else:
            key = json.loads(args.key.read_text(encoding='utf-8'))
            result = detect(args.input.read_bytes(), key, same_encoder_profile=args.same_encoder_profile,
                            tolerance=args.tolerance)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
