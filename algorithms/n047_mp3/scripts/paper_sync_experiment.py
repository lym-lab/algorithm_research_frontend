"""Evaluate the erasure-correcting extension on controlled transcodes and edits."""

import argparse
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import wave

from n047.paper import audio_frames, recompress
from n047.paper_sync import PROFILE, detect, embed
from scripts.experiment import ffmpeg, sample_paths, snr_db


ROOT = Path(__file__).resolve().parent.parent
RANGES = ((0.78, 1.30), (2.17, 2.48))
EDITS = ('mute_reencoded', 'substitution_reencoded', 'deletion_reencoded', 'insertion_reencoded')


def wav_file(path, pcm, rate, channels):
    with wave.open(str(path), 'wb') as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(pcm)


def edited_pcm(pcm, left, right, scenario, donor):
    middle = pcm[left:right]
    if scenario == 'mute_reencoded':
        return pcm[:left] + bytes(len(middle)) + pcm[right:]
    if scenario == 'substitution_reencoded':
        return pcm[:left] + donor[:len(middle)] + pcm[right:]
    if scenario == 'deletion_reencoded':
        return pcm[:left] + pcm[right:]
    return pcm[:left] + donor[:len(middle)] + pcm[left:]


def scenario_metrics(result, time_range, rate):
    if time_range is None:
        return {}
    start, stop = (round(t * rate) for t in time_range)
    if 'intervals' not in result:
        return {'truth_sample_range': [start, stop], 'time_iou': 0.0}
    intervals = [(round(row['start_s'] * rate), round(row['end_s'] * rate)) for row in result['intervals']]
    intersection = sum(max(0, min(stop, b) - max(start, a)) for a, b in intervals)
    predicted = sum(b - a for a, b in intervals)
    return {
        'truth_sample_range': [start, stop],
        'time_iou': intersection / (predicted + stop - start - intersection),
    }


def encoder_skip(path):
    query = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'a:0', '-read_intervals', '%+#1',
        '-show_packets', '-of', 'json', str(path),
    ])
    packets = json.loads(query)['packets']
    for item in packets[0].get('side_data_list', []):
        if item.get('side_data_type') == 'Skip Samples':
            return item['skip_samples']
    return 0


def run_sample(source, donor, directory, origin, ranges):
    prepared = directory / 'prepared.mp3'
    protected = directory / 'protected.mp3'
    ffmpeg('-y', '-i', source, '-ar', 44100, '-ac', 2, '-c:a', 'libmp3lame',
           '-b:a', '128k', '-map_metadata', -1, prepared)
    start = perf_counter()
    with TemporaryDirectory(dir=directory) as scratch:
        temporary = Path(scratch) / 'protected.mp3'
        key = embed(prepared, temporary)
        temporary.replace(protected)
    calibration_s = perf_counter() - start
    (directory / 'sync.key').write_text(json.dumps(key, separators=(',', ':')), encoding='utf-8')
    base_mp3 = protected.read_bytes()
    first = next(audio_frames(base_mp3))
    pcm = ffmpeg('-i', protected, '-f', 's16le', '-')
    donor_pcm = ffmpeg('-i', donor, '-ar', first.rate, '-ac', first.channels, '-f', 's16le', '-')
    benign = directory / 'reencoded.mp3'
    recompress(protected, benign)
    control = directory / 'pcm_roundtrip.wav'
    wav_file(control, pcm, first.rate, first.channels)
    roundtrip = directory / 'pcm_roundtrip.mp3'
    ffmpeg('-y', '-i', control, '-c:a', 'libmp3lame', '-b:a', '128k', '-map_metadata', -1, roundtrip)
    other = directory / 'other_bitrate.mp3'
    ffmpeg('-y', '-i', protected, '-c:a', 'libmp3lame', '-b:a', '96k', '-map_metadata', -1, other)
    paths = [('plain', prepared, None), ('unchanged', protected, None),
             ('benign_reencoded', benign, None), ('pcm_roundtrip', roundtrip, None),
             ('other_bitrate', other, None)]
    for index, time_range in enumerate(ranges):
        left, right = (round(t * first.rate) * first.channels * 2 for t in time_range)
        if len(pcm) < right or len(donor_pcm) < right - left:
            raise ValueError('Insufficient audio for the controlled edit')
        for scenario in EDITS:
            name = f'{index}_{scenario}'
            wave_path = directory / f'{name}.wav'
            output = directory / f'{name}.mp3'
            wav_file(wave_path, edited_pcm(pcm, left, right, scenario, donor_pcm), first.rate, first.channels)
            ffmpeg('-y', '-i', wave_path, '-c:a', 'libmp3lame', '-b:a', '128k', '-map_metadata', -1, output)
            paths.append((scenario, output, time_range))

    rows = []
    for scenario, path, time_range in paths:
        ffmpeg('-i', path, '-f', 'null', '-')
        start = perf_counter()
        result = detect(path.read_bytes(), key, same_encoder_profile=scenario not in ('unchanged', 'plain'))
        duration = perf_counter() - start
        metrics = scenario_metrics(result, time_range, first.rate)
        rows.append({'scenario': scenario, 'file': path.name, 'detection_s': round(duration, 4), **result, **metrics})
    return {
        'sample': source.stem, 'source': origin, 'donor': donor.stem,
        'normalization': 'FFmpeg libmp3lame, 44100 Hz stereo 128 kbps',
        'calibration_and_protection_s': round(calibration_s, 4),
        'test_encoder_skip_samples': encoder_skip(benign),
        'snr_db': snr_db(prepared, protected),
        'payload_bits': key['payload_bits'], 'encoded_carrier_bits': len(key['positions']),
        'rows': rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, default=ROOT / '.audit/paper-sync-validation')
    parser.add_argument('--results', type=Path)
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.results is None:
        name = 'paper_sync_holdout' if args.holdout else 'paper_sync_validation'
        args.results = ROOT / 'results' / (name + '.json')
    args.results.parent.mkdir(parents=True, exist_ok=True)
    if args.holdout:
        sources = sample_paths(args.work, None, speech_ids=(
            '1272-128104-0003', '1272-135031-0000', '1272-141231-0000'))
        ranges = ((1.08, 1.45),)
    else:
        sources = sample_paths(args.work, ROOT / 'upstream/MP3tamperdetection/classic15.mp3')
        ranges = RANGES
    measurements = []
    for index, (source, origin) in enumerate(sources):
        directory = args.work / source.stem
        directory.mkdir(exist_ok=True)
        donor = sources[(index + 1) % len(sources)][0]
        print(f'Sync experiment: {source.stem}', flush=True)
        measurement = run_sample(source, donor, directory, origin, ranges)
        for row in measurement['rows']:
            print(row['scenario'], row['status'], row.get('recovery'), row.get('time_iou'), flush=True)
        measurements.append(measurement)
    result = {
        'profile': PROFILE, 'environment': platform.platform(),
        'edit_pcm_ranges_s': ranges,
        'ffmpeg': subprocess.check_output(['ffmpeg', '-version'], text=True).splitlines()[0],
        'python': platform.python_version(),
        'results': measurements,
    }
    args.results.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
