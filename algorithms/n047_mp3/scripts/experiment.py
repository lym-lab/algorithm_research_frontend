"""Run the N047 controlled tests using recorded speech and the author's clip."""

from array import array
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import secrets
import subprocess
import sys
from time import perf_counter
from urllib.request import urlopen

from n047.mp3 import frames, stream_bounds
from n047.watermark import detect, protect


ROOT = Path(__file__).resolve().parent.parent
DATASET = 'https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy'
ROWS = ('https://datasets-server.huggingface.co/first-rows?'
        'dataset=hf-internal-testing%2Flibrispeech_asr_dummy&config=clean&split=validation')
SPEECH_IDS = ('1272-128104-0000', '1272-128104-0001', '1272-128104-0002')


def ffmpeg(*arguments):
    return subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', '-xerror', *map(str, arguments)],
                          check=True, capture_output=True, timeout=120).stdout


def sample_paths(cache, upstream_audio, *, speech_ids=SPEECH_IDS):
    missing = [identity for identity in speech_ids if not (cache / f'{identity}.flac').exists()]
    if missing:
        with urlopen(ROWS, timeout=30) as response:
            rows = {entry['row']['id']: entry['row'] for entry in json.load(response)['rows']}
        for identity in missing:
            with urlopen(rows[identity]['audio'][0]['src'], timeout=30) as response:
                content = response.read()
            if not content.startswith(b'fLaC'):
                raise ValueError(f'Unexpected audio format for {identity}')
            (cache / f'{identity}.flac').write_bytes(content)
    paths = [(cache / f'{identity}.flac', DATASET) for identity in speech_ids]
    if upstream_audio is not None and upstream_audio.is_file():
        paths.append((upstream_audio, 'https://github.com/SalmaMasmoudi/MP3tamperdetection'))
    return paths


def encode(source, target, bitrate, audio_filter=None):
    filters = ('-af', audio_filter) if audio_filter else ()
    ffmpeg('-y', '-i', source, *filters, '-ar', 44100, '-map_metadata', -1,
           '-c:a', 'libmp3lame', '-b:a', f'{bitrate}k', '-reservoir', 0, '-write_xing', 0,
           '-id3v2_version', 0, target)
    return target.read_bytes()


def decode_pcm(path):
    samples = array('h')
    samples.frombytes(ffmpeg('-i', path, '-f', 's16le', '-'))
    if sys.byteorder != 'little':
        samples.byteswap()
    return samples


def snr_db(before, after):
    src, dst = decode_pcm(before), decode_pcm(after)
    if len(src) != len(dst):
        raise ValueError('Different decoded lengths before and after embedding')
    power = sum(value ** 2 for value in src)
    error = sum((a - b) ** 2 for a, b in zip(src, dst))
    return 10 * math.log10(power / error) if power and error else None


def frame_bytes(data):
    return [data[frame.offset:frame.end] for frame in frames(data) if not frame.info]


def cases_for(source, work, key):
    base_path = work / 'base.mp3'
    protected_path = work / 'protected.mp3'
    base = encode(source, base_path, 128)
    start = perf_counter()
    protected, embedding = protect(base, key)
    embed_s = perf_counter() - start
    protected_path.write_bytes(protected)
    replacements = encode(source, work / 'filtered.mp3', 128, 'lowpass=f=700,volume=0.35')
    original_frames = frame_bytes(protected)
    alternate_frames = frame_bytes(replacements)
    if len(original_frames) != len(alternate_frames):
        raise ValueError('Filter changed the number of MP3 frames')
    prefix = protected[:stream_bounds(protected)[0]]
    left = len(original_frames) // 3
    right = left + min(32, len(original_frames) // 5)

    changed_frames = original_frames[:left] + alternate_frames[left:right] + original_frames[right:]
    local = prefix + b''.join(changed_frames)
    deletion = prefix + b''.join(original_frames[:left] + original_frames[right:])
    duplication = prefix + b''.join(original_frames[:right] + original_frames[left:right] + original_frames[right:])
    recoded = encode(protected_path, work / 'reencoded-96k.mp3', 96)
    conditions = [
        ('plain', base, None), ('intact', protected, False), ('local_replace', local, True),
        ('cut_frames', deletion, True), ('copy_frames', duplication, True),
        ('reencode_96k_without_tag', recoded, None), ('reencode_96k_with_tag', prefix + recoded, None),
    ]
    quality = snr_db(base_path, protected_path)
    rows = []
    details = {}
    for scenario, data, expected_changed in conditions:
        path = work / f'{scenario}.mp3'
        path.write_bytes(data)
        ffmpeg('-i', path, '-f', 'null', '-')
        start = perf_counter()
        result = detect(data, key)
        duration = perf_counter() - start
        truth = set(range(left, right)) if scenario == 'local_replace' else set()
        prediction = set(itertools.chain.from_iterable(
            range(region['frame_start'], region['frame_end_exclusive']) for region in result['intervals']
        ))
        row = {
            'sample': source.stem, 'scenario': scenario, 'expected_changed': expected_changed,
            'status': result['status'], 'frames': result['frames'],
            'registered_frames': result.get('registered_frames'),
            'watermark_ber': result.get('watermark_ber'), 'compared_frames': result.get('frames_verified'),
            'suspect_frames': result.get('suspect_frames'), 'detection_s': round(duration, 5),
            'embedding_s': round(embed_s, 5) if scenario == 'intact' else None,
            'embedding_snr_db': round(quality, 3) if scenario == 'intact' and quality is not None else None,
            'embedded_frames': embedding['watermarked_frames'] if scenario == 'intact' else None,
            'changed_sign_bits': embedding['changed_sign_bits'] if scenario == 'intact' else None,
            'localization_iou': len(truth & prediction) / len(truth | prediction) if truth else None,
        }
        details[scenario] = {**result, 'expected_frame_interval': [left, right] if truth else None}
        rows.append(row)
    return rows, details


def plot_case(details, target):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    case = details['local_replace']
    rate = case['sample_rate']
    start, end = case['expected_frame_interval']
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        figure, axes = plt.subplots(figsize=(8, 2.45), layout='constrained')
        axes.broken_barh([(start * 1152 / rate, (end - start) * 1152 / rate)], (1.1, 0.6), facecolors='#4657aa')
        axes.broken_barh([(part['start_s'], part['end_s'] - part['start_s'])
                          for part in case['intervals']], (0.1, 0.6), facecolors='#bf5a29')
        axes.set(yticks=[0.4, 1.4], yticklabels=['Detected', 'Ground truth'],
                 xlim=(0, case['duration_s']), ylim=(0, 1.85), xlabel='MPEG audio time (s)',
                 title='LibriSpeech 1272-128104-0000 · local replacement')
        axes.grid(axis='x', alpha=.25)
        figure.savefig(target, dpi=180)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--work', type=Path, default=ROOT / '.audit/experiment')
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    rows, details, sources = [], {}, {}
    for source, origin in sample_paths(args.work, ROOT / 'upstream/MP3tamperdetection/classic15.mp3'):
        work = args.work / source.stem
        work.mkdir(exist_ok=True)
        print(f'Testing {source.stem}', flush=True)
        records, results = cases_for(source, work, key)
        rows.extend(records)
        details[source.stem] = results
        sources[source.stem] = {'url': origin, 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()}
    positives = [row for row in rows if row['expected_changed'] is True]
    negatives = [row for row in rows if row['expected_changed'] is False]
    scored = positives + negatives
    summary = {
        'environment': {'system': platform.platform(), 'python': platform.python_version(),
                        'ffmpeg': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0],
                        'utc': datetime.now(timezone.utc).isoformat()},
        'sources': sources, 'cases': rows, 'details': details,
        'metrics': {
            'positives': len(positives), 'negatives': len(negatives),
            'accuracy': sum(row['status'] == ('changed' if row['expected_changed'] else 'intact') for row in scored) / len(scored),
            'false_positive_rate': sum(row['status'] == 'changed' for row in negatives) / len(negatives),
            'false_negative_rate': sum(row['status'] != 'changed' for row in positives) / len(positives),
            'mean_localization_iou': sum(row['localization_iou'] or 0 for row in rows) / len(negatives),
        },
    }
    with (args.results / 'cases.csv').open('w', newline='', encoding='utf-8') as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.results / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    plot_case(details[SPEECH_IDS[0]], args.results / 'case.png')
    print(json.dumps(summary['metrics'], indent=2))


if __name__ == '__main__':
    main()
