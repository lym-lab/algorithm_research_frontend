"""Paper-derived region-2 experiments, separate from the registered-file demo."""

import argparse
from collections import Counter
from dataclasses import dataclass
from heapq import heapify, heappop, heappush, nsmallest
from itertools import zip_longest
import json
from math import sqrt
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .mp3 import MP3Error, frames, stream_bounds
from .watermark import bit_value, put_bit, suspect_intervals


PROFILE = 'n047-main-data-begin-region2-v1'
NC_THRESHOLD = 0.9
SITES_PER_FRAME = 32


def audio_frames(data, region2_details=False):
    return (frame for frame in frames(data, region2_details=region2_details) if not frame.info)


def main_data_begin(data):
    """MPEG-1 side information's 9-bit reservoir pointer, in bytes."""
    return [frame.main_data_begin for frame in audio_frames(data)]


def huffman_lengths(values):
    heap = [(count, symbol, symbol) for symbol, count in Counter(values).items()]
    heapify(heap)
    while len(heap) > 1:
        left_count, left_low, left = heappop(heap)
        right_count, right_low, right = heappop(heap)
        heappush(heap, (left_count + right_count, min(left_low, right_low), (left, right)))
    lengths = {}
    pending = [(heap[0][2], 0)]
    while pending:
        node, depth = pending.pop()
        if isinstance(node, int):
            lengths[node] = max(1, depth)
        else:
            pending.extend((child, depth + 1) for child in node)
    return lengths


def canonical_codes(lengths):
    code = previous = 0
    codes = {}
    for symbol, length in sorted(lengths.items(), key=lambda row: (row[1], row[0])):
        if not 0 < length <= 32 or not 0 <= symbol < 512:
            raise MP3Error('复现实验密钥中的 Huffman 表无效')
        code <<= length - previous
        if code >= 1 << length:
            raise MP3Error('复现实验密钥中的 Huffman 码长冲突')
        codes[symbol] = (code, length)
        code += 1
        previous = length
    return codes


def encode_features(features, codes):
    return ''.join(format(codes[value][0], f'0{codes[value][1]}b') for value in features)


def decode_features(bits, codes, expected):
    by_word = {(width, word): symbol for symbol, (word, width) in codes.items()}
    length = word = 0
    output = []
    max_length = max(width for width, _ in by_word)
    for bit in bits:
        word = (word << 1) | (bit == '1')
        length += 1
        symbol = by_word.get((length, word))
        if symbol is not None:
            output.append(symbol)
            word = length = 0
        elif length >= max_length:
            raise MP3Error('提取位串与 Huffman 码表不匹配')
    if length or len(output) != expected:
        raise MP3Error('提取位串无法恢复指定帧数的 main_data_begin')
    return output


def recompress(source, target, ffmpeg='ffmpeg'):
    leader = next(audio_frames(Path(source).read_bytes()), None)
    if leader is None:
        raise MP3Error('输入不含有效音频帧')
    try:
        subprocess.run([
            ffmpeg, '-v', 'error', '-xerror', '-y', '-i', str(source),
            '-ar', str(leader.rate), '-ac', str(leader.channels),
            '-c:a', 'libmp3lame', '-b:a', f'{leader.bitrate}k',
            '-map_metadata', '-1', str(target),
        ], check=True, capture_output=True, timeout=180)
    except subprocess.CalledProcessError as error:
        raise MP3Error(error.stderr.decode(errors='replace').strip()) from error


@dataclass(frozen=True)
class Calibration:
    original_features: list[int]
    recompressed_features: list[int]
    candidate_sites: list[list[int]]
    sample_rate: int


def calibrate(data, doubly_compressed, *, preferred_magnitude=1, min_magnitude=1):
    if min_magnitude < 1:
        raise MP3Error('最小幅值必须为正整数')
    start, _ = stream_bounds(data)
    original_features, recompressed_features, sites = [], [], []
    rate = None
    for source, target in zip_longest(audio_frames(data, True), audio_frames(doubly_compressed, True)):
        if target is not None:
            recompressed_features.append(target.main_data_begin)
        if source is None:
            continue
        rate = source.rate
        original_features.append(source.main_data_begin)
        if target is None:
            sites.append([])
            continue
        if (source.rate, source.channels) != (target.rate, target.channels):
            raise MP3Error('原始和校准音频的采样率、声道数须一致')
        # Rank only spectral lines with a valid region-2 site in both frames.
        comparable = source.region2.keys() & target.region2.keys()
        if min_magnitude > 1:
            comparable = [p for p in comparable if min(abs(source.region2[p].value),
                                                       abs(target.region2[p].value)) >= min_magnitude]
        selected = nsmallest(SITES_PER_FRAME, comparable, key=lambda address: (
            abs(source.region2[address].value - target.region2[address].value),
            abs(abs(source.region2[address].value) - preferred_magnitude),
            abs(source.region2[address].value), address,
        ))
        frame_sites = []
        for address in selected:
            logical = source.region2[address].logical_sign_bit
            physical = source.main_byte_offsets[logical // 8] * 8 + logical % 8
            frame_sites.append(physical - start * 8)
        sites.append(frame_sites)
    if rate is None or not recompressed_features:
        raise MP3Error('没有可配对的原始与重压缩音频帧')
    return Calibration(original_features, recompressed_features, sites, rate)


def protect(data, calibration, *, one_bit_per_frame=False):
    features = calibration.original_features
    lengths = huffman_lengths(features)
    payload = encode_features(features, canonical_codes(lengths))
    sites = calibration.candidate_sites
    if one_bit_per_frame:
        sites = [row[:1] for row in sites]
        available = sum(map(len, sites))
        if available < len(payload):
            raise MP3Error(f'每帧 1 位时最多 {len(features)} 位，校准后可用 {available} 位，'
                           f'完整 Huffman 负载需要 {len(payload)} 位，停止写入')
    # Spread first-ranked sites across frames before taking lower-ranked sites.
    candidates = (site for rank in zip_longest(*sites) for site in rank if site is not None)
    positions = [position for position, _ in zip(candidates, payload)]
    if len(positions) != len(payload):
        raise MP3Error(f'校准后 region2 只有 {len(positions)} 个可用位置，负载要求 {len(payload)} 位')
    offset, _ = stream_bounds(data)
    result = bytearray(data)
    for position, bit in zip(positions, payload):
        put_bit(result, position + offset * 8, bit == '1')
    thresholds = [abs(a - b) for a, b in zip(features, calibration.recompressed_features)]
    key = {
        'profile': PROFILE,
        'positions': positions,
        'code_lengths': lengths,
        'frames': len(features),
        'thresholds': thresholds,
        'reference_bits': payload,
        'sample_rate': calibration.sample_rate,
    }
    stats = {
        'frames': len(features),
        'calibration_frames': len(calibration.recompressed_features),
        'frames_with_region2_candidates': sum(bool(sites) for sites in calibration.candidate_sites),
        'candidate_bits': sum(map(len, sites)),
        'payload_bits': len(payload),
        'raw_feature_bits': 9 * len(features),
    }
    return bytes(result), key, stats


def compare_frames(reference, candidate, thresholds, sample_rate):
    """Algorithms 2 and 3, using equality to the calibrated per-frame threshold."""
    compared = min(len(reference), len(candidate), len(thresholds))
    suspect = [i for i in range(compared) if abs(candidate[i] - reference[i]) != thresholds[i]]
    return {
        'compared_frames': compared,
        'unclassified_candidate_frames': len(candidate) - compared,
        'doubly_compressed_frames': compared - len(suspect),
        'suspect_frames': len(suspect),
        'intervals': suspect_intervals(suspect, sample_rate),
    }


def normalized_correlation(reference, observed):
    products = sum(a == b == '1' for a, b in zip(reference, observed))
    norm = sqrt(reference.count('1') * observed.count('1'))
    return products / norm if norm else float(reference == observed)


def detect(data, key, ber_baseline=0.0, localize_recompressed=False, *, sync_cut=None):
    if key['profile'] != PROFILE or not 0 <= ber_baseline <= 1:
        raise MP3Error('密钥版本或 BER 阈值不适用于此复现实验')
    if sync_cut is not None and sync_cut < 0:
        raise MP3Error('裁剪样本数须非负')
    candidate = list(audio_frames(data))
    if not candidate or candidate[0].rate != key['sample_rate']:
        raise MP3Error('音频采样率与校准密钥不匹配')
    start, end = stream_bounds(data)
    offsets = key['positions']
    if any(position < 0 or position >= (end - start) * 8 for position in offsets):
        return {'status': 'unverified', 'reason': 'positions_outside_stream', 'frames': len(candidate)}
    observed = ''.join(str(bit_value(data, start * 8 + position)) for position in offsets)
    nc = normalized_correlation(key['reference_bits'], observed)
    if nc < NC_THRESHOLD:
        if sync_cut is not None:
            from .figure18 import receive, trial
            from .hybrid import raw_decode
            audio = receive(data)
            rebuilt, stats = trial(data, audio, raw_decode(data, audio), key, sync_cut)
            if not stats['physical']['exact']:
                return {'status': 'unverified', 'reason': 'synchronization_failed', 'nc': nc,
                        'frames': len(candidate), 'reconstruction': stats}
            verified = detect(rebuilt, key, ber_baseline, localize_recompressed)
            return {**verified, 'nc_before': nc, 'reconstruction': stats}
        return {'status': 'unverified', 'reason': 'synchronization_required', 'nc': nc, 'frames': len(candidate)}
    codes = canonical_codes({int(symbol): length for symbol, length in key['code_lengths'].items()})
    try:
        reference = decode_features(observed, codes, key['frames'])
    except MP3Error:
        return {'status': 'unverified', 'reason': 'payload_not_decodable', 'nc': nc, 'frames': len(candidate)}
    values = [frame.main_data_begin for frame in candidate]
    compared = min(len(reference), len(values))
    wrong_bits = sum((a ^ b).bit_count() for a, b in zip(reference, values))
    ber = wrong_bits / (9 * compared)
    changed = ber > ber_baseline or len(reference) != len(values)
    result = {
        'status': 'changed' if changed else 'intact',
        'nc': nc,
        'ber': ber,
        'ber_baseline': ber_baseline,
        'frames': len(values),
        'reference_frames': len(reference),
        'ber_compared_frames': compared,
    }
    if changed and localize_recompressed:
        result['localization'] = compare_frames(reference, values, key['thresholds'], key['sample_rate'])
    return result


def main():
    parser = argparse.ArgumentParser(prog='python -m n047.paper')
    sub = parser.add_subparsers(dest='action', required=True)
    verify = sub.add_parser('detect', help='Verify using the saved positions and Huffman model')
    verify.add_argument('input', type=Path)
    verify.add_argument('key', type=Path)
    verify.add_argument('--ber-baseline', type=float, default=0.0)
    verify.add_argument('--localize-recompressed', action='store_true')
    verify.add_argument('--sync-cut', type=int, help='Try Figure 18 at low NC with this PCM cut')
    embed = sub.add_parser('protect', help='Calibrate and embed the main_data_begin vector')
    embed.add_argument('input', type=Path)
    embed.add_argument('output', type=Path)
    embed.add_argument('key', type=Path)
    embed.add_argument('--recompressed', type=Path)
    embed.add_argument('--one-bit-per-frame', action='store_true', help='Enforce section 4.4 capacity')
    embed.add_argument('--spectral-key', action='store_true', help='Also store granule and line positions')
    embed.add_argument('--min-magnitude', type=int, default=1, help='Experimental carrier strength filter')
    args = parser.parse_args()
    try:
        data = args.input.read_bytes()
        if args.action == 'protect':
            if args.output.exists() or args.key.exists() or args.output.resolve() == args.key.resolve():
                raise MP3Error('请指定两个不同的新输出路径')
            with TemporaryDirectory(prefix='n047-calibration-') as tmp:
                recoded = args.recompressed or Path(tmp) / 'recompressed.mp3'
                if args.recompressed is None:
                    recompress(args.input, recoded)
                paired = calibrate(data, recoded.read_bytes(), min_magnitude=args.min_magnitude)
                output, key, result = protect(data, paired, one_bit_per_frame=args.one_bit_per_frame)
                if args.spectral_key:
                    from .figure18 import add_coordinates
                    add_coordinates(data, key)
                result['one_bit_per_frame'] = args.one_bit_per_frame
                result['min_magnitude'] = args.min_magnitude
            created = []
            try:
                with args.key.open('x', encoding='utf-8') as file:
                    created.append(args.key)
                    json.dump(key, file, separators=(',', ':'))
                with args.output.open('xb') as file:
                    created.append(args.output)
                    file.write(output)
            except OSError:
                for path in created:
                    path.unlink(missing_ok=True)
                raise
        else:
            key = json.loads(args.key.read_text(encoding='utf-8'))
            result = detect(data, key, args.ber_baseline, args.localize_recompressed, sync_cut=args.sync_cut)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
