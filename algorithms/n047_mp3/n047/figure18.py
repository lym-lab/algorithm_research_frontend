"""Figure 18 experiment. Rebuild from received PCM, then read the saved positions."""
import argparse
import json
from pathlib import Path

from .hybrid import raw_decode
from .mp3 import MP3Error, frames, stream_bounds
from .paper import (NC_THRESHOLD, PROFILE, canonical_codes, compare_frames, decode_features,
                    normalized_correlation)
from .rebuild import rebuild
from .watermark import bit_value


def add_coordinates(data, key):
    """Registration only. The detector never needs the pre-encode file."""
    start, _ = stream_bounds(data)
    positions = set(key['positions'])
    found = {}
    index = 0
    for frame in frames(data, region2_details=True):
        if frame.info:
            continue
        key['channels'] = frame.channels
        for (slot, line), item in frame.region2.items():
            offset, bit = divmod(item.logical_sign_bit, 8)
            address = 8*(frame.main_byte_offsets[offset]-start) + bit
            if address in positions:
                found[address] = (index, slot, line)
        index += 1
    if len(found) != len(positions):
        raise MP3Error('密钥位点与校准文件不匹配')
    key['spectral_sites'] = [found[p] for p in key['positions']]


def assess(observed, key, features):
    # An absent coefficient has no sign. Never substitute the reference bit.
    expected = key['reference_bits']
    if len(observed) != len(expected) or not observed:
        raise MP3Error('登记载体和负载位数不匹配')
    known = [(a, b) for a, b in zip(expected, observed) if b is not None]
    missing = len(expected)-len(known)
    errors = sum(a != b for a, b in known)
    result = {'available': len(known), 'missing': missing, 'wrong': errors,
              'payload_bits': len(expected), 'exact': missing == errors == 0}
    if missing:
        if known:
            result['nc_on_available_only'] = normalized_correlation(
                ''.join(a for a, _ in known), ''.join(b for _, b in known))
        return {**result, 'status': 'unverified', 'reason': 'missing_bits'}
    bits = ''.join(observed)
    nc = normalized_correlation(expected, bits)
    result['nc'] = nc
    if nc < NC_THRESHOLD:
        return {**result, 'status': 'unverified', 'reason': 'low_correlation'}
    codes = canonical_codes({int(symbol): length for symbol, length in key['code_lengths'].items()})
    try:
        reference = decode_features(bits, codes, key['frames'])
    except MP3Error:
        return {**result, 'status': 'unverified', 'reason': 'invalid_huffman_stream'}
    if errors:
        return {**result, 'status': 'unverified', 'reason': 'payload_mismatch'}
    compared = min(len(reference), len(features))
    ber = sum((x ^ y).bit_count() for x, y in zip(reference, features)) / (9*compared)
    result.update(feature_ber=ber, status='intact' if features == reference else 'changed')
    if features != reference:
        result['algorithm2'] = compare_frames(reference, features, key['thresholds'], key['sample_rate'])
    return result


def measure(data, audio, key):
    if key['profile'] != PROFILE or not audio or audio[0].rate != key['sample_rate']:
        raise MP3Error('实验密钥或采样率不匹配')
    start, end = stream_bounds(data)
    features = [f.main_data_begin for f in audio]
    bits = [str(bit_value(data, start*8+p)) if 0 <= p < (end-start)*8 else None
            for p in key['positions']]
    result = {'physical': assess(bits, key, features)}
    if 'spectral_sites' in key:
        if key['channels'] != audio[0].channels:
            raise MP3Error('声道配置不匹配')
        signs = []
        for index, slot, line in key['spectral_sites']:
            sign = audio[index].long_signs.get((slot, line)) if 0 <= index < len(audio) else None
            signs.append(None if sign is None else str(sign))
        result['spectral'] = assess(signs, key, features)
    return result


def receive(data):
    return [f for f in frames(data, long_signs=True, byte_offsets=True) if not f.info]


def trial(data, audio, pcm, key, cut):
    import numpy as np
    rebuilt, stats = rebuild(data, audio, pcm, cut)
    check = [f for f in frames(rebuilt, long_signs=True) if not f.info]
    if len(check) != len(audio) or any((a.offset, a.end, a.side) != (b.offset, b.end, b.side)
                                      for a, b in zip(audio, check)):
        raise MP3Error('重建导致帧布局或侧信息变化')
    restored = raw_decode(rebuilt, check)
    diff = (restored[:len(pcm)-cut] - pcm[cut:]).astype(float)
    power = float(np.sum(pcm[cut:].astype(float)**2))
    noise = float(np.sum(diff**2))
    report = {'cut_samples': cut, 'ffmpeg_decoded': True, 'side_preserved': True,
              'pcm_identical_on_overlap': noise == 0,
              'overlap_snr_db': 10*np.log10(power/noise) if power and noise else None,
              **stats, **measure(rebuilt, check, key)}
    return rebuilt, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('key', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cut', type=int, required=True, help='PCM samples per channel to remove at the start')
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise MP3Error('请指定新的重建输出路径')
        data = args.input.read_bytes()
        key = json.loads(args.key.read_text(encoding='utf-8'))
        audio = receive(data)
        before = measure(data, audio, key)
        output, after = trial(data, audio, raw_decode(data, audio), key, args.cut)
        with args.output.open('xb') as stream:
            stream.write(output)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f'{error}\n')
    print(json.dumps({'before': before, 'rebuilt': after}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
