"""One-bit checksum hypothesis for §4.3. No reference features in the key."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .figure18 import add_coordinates, receive
from .mp3 import MP3Error, stream_bounds
from .paper import calibrate, recompress
from .watermark import put_bit, suspect_intervals

PROFILE = 'n047-parity-hypothesis-v1'


def parity(value):
    return value.bit_count() % 2


def possible_originals(current, threshold, bit):
    # Necessary conditions for a match, not a decoder for the original pointer.
    return {x for x in (current-threshold, current+threshold)
            if 0 <= x <= 511 and parity(x) == bit}


def embed(data, pair):
    key = dict(profile=PROFILE, frames=len(pair.original_features), sample_rate=pair.sample_rate,
               positions=[], thresholds=[])
    out = bytearray(data)
    start = stream_bounds(data)[0] * 8
    indices = []
    for i, (x, y, sites) in enumerate(zip(pair.original_features, pair.recompressed_features,
                                         pair.candidate_sites)):
        if sites:
            indices.append(i)
            key['positions'].append(sites[0])
            key['thresholds'].append(abs(x-y))
            put_bit(out, start+sites[0], parity(x))
    if not indices:
        raise MP3Error('没有可写入的一位校验载体')
    add_coordinates(data, key)
    if indices != [f for f, _, _ in key['spectral_sites']]:
        raise MP3Error('校准位置与逻辑帧不一致')
    del key['positions']
    return bytes(out), key


def inspect(audio, key, *, recoded):
    if (key['profile'] != PROFILE or not audio or audio[0].channels != key['channels']
            or audio[0].rate != key['sample_rate']):
        raise MP3Error('音频或实验密钥不匹配')
    sites = key['spectral_sites']
    if (not sites or len(sites) != len(key['thresholds']) or
            not all(0 <= f < key['frames'] and (i == 0 or f > sites[i-1][0])
                    for i, (f, _, _) in enumerate(sites))):
        raise MP3Error('实验密钥的帧序号或阈值异常')
    if len(audio) != key['frames']:
        return {'status': 'unverified', 'reason': 'frame_count_changed',
                'received_frames': len(audio)}
    missing, incompatible, ambiguous = [], [], []
    for (i, slot, line), threshold in zip(sites, key['thresholds']):
        bit = audio[i].long_signs.get((slot, line))
        if bit is None:
            missing.append(i)
            continue
        options = possible_originals(audio[i].main_data_begin, threshold if recoded else 0, bit)
        if not options:
            incompatible.append(i)
        elif len(options) > 1:
            ambiguous.append(i)
    unknown = len(audio) - len(sites) + len(missing)
    return dict(status='inconsistent' if incompatible else
                ('unverified' if unknown or ambiguous else 'compatible'),
                evaluated=len(sites)-len(missing), skipped=len(audio)-len(sites),
                missing=len(missing), ambiguous=len(ambiguous), incompatible=len(incompatible),
                intervals=suspect_intervals(incompatible, key['sample_rate']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    protect = commands.add_parser('protect')
    protect.add_argument('source', type=Path)
    protect.add_argument('output', type=Path)
    detect = commands.add_parser('detect')
    detect.add_argument('source', type=Path)
    detect.add_argument('--recoded', action='store_true', help='Test the calibrated distance constraint')
    for command in (protect, detect):
        command.add_argument('key', type=Path)
    args = parser.parse_args()
    data = args.source.read_bytes()
    if args.mode == 'protect':
        if args.output.exists() or args.key.exists() or args.output.resolve() == args.key.resolve():
            parser.error('请指定两个不同的新文件')
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'calibration.mp3'
            recompress(args.source, target)
            marked, key = embed(data, calibrate(data, target.read_bytes()))
        with args.output.open('xb') as f:
            f.write(marked)
        with args.key.open('x', encoding='utf-8') as f:
            json.dump(key, f)
        report = {'frames': key['frames'], 'embedded': len(key['spectral_sites'])}
    else:
        report = inspect(receive(data), json.loads(args.key.read_text(encoding='utf-8')),
                         recoded=args.recoded)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
