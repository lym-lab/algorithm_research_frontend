"""Measure the paper-derived profile, keeping known-vector and blind cases distinct."""

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

from n047.paper import calibrate, compare_frames, detect, main_data_begin, protect, recompress
from scripts.experiment import ffmpeg, sample_paths, snr_db


ROOT = Path(__file__).resolve().parent.parent


def measured_case(source, directory):
    data = source.read_bytes()
    double = directory / 'calibration.mp3'
    protected = directory / 'protected.mp3'
    after_codec = directory / 'protected-reencoded.mp3'
    muted = directory / 'protected-mute-reencoded.mp3'

    start = perf_counter()
    recompress(source, double)
    double_data = double.read_bytes()
    paired = calibrate(data, double_data)
    protected_bytes, key, stats = protect(data, paired)
    embedding_s = perf_counter() - start
    protected.write_bytes(protected_bytes)
    with (directory / 'test-key.json').open('w', encoding='utf-8') as handle:
        json.dump(key, handle, separators=(',', ':'))
    ffmpeg('-i', protected, '-f', 'null', '-')

    start = perf_counter()
    intact = detect(protected_bytes, key)
    detection_s = perf_counter() - start
    if intact['status'] != 'intact' or intact['ber'] != 0 or intact['nc'] != 1:
        raise ValueError('Untouched watermark did not pass the paper-profile round trip')
    if main_data_begin(protected_bytes) != paired.original_features:
        raise ValueError('Region 2 embedding changed side information')

    recompress(protected, after_codec)
    ffmpeg('-y', '-i', protected, '-af', "volume=0:enable='between(t,0.78,1.30)'",
           '-c:a', 'libmp3lame', '-b:a', '128k', muted)
    reencoded = detect(after_codec.read_bytes(), key, localize_recompressed=True)
    muted_detect = detect(muted.read_bytes(), key, localize_recompressed=True)
    known_vector = compare_frames(paired.original_features, main_data_begin(double_data),
                                  key['thresholds'], paired.sample_rate)
    return {
        'sample': source.stem, 'embedding': stats, 'decode_exit_code': 0,
        'embedding_and_calibration_s': round(embedding_s, 4), 'intact_detection_s': round(detection_s, 4),
        'snr_db': snr_db(source, protected), 'unchanged': intact,
        'untampered_reencoded': reencoded, 'local_mute_reencoded': muted_detect,
        'calibration_threshold_self_check_known_vector': known_vector,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', type=Path, default=ROOT / 'results/paper_validation.json')
    parser.add_argument('--work', type=Path, default=ROOT / '.audit/paper-validation')
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    source_paths = sample_paths(args.work, ROOT / 'upstream/MP3tamperdetection/classic15.mp3')
    results = []
    for source, origin in source_paths:
        directory = args.work / source.stem
        directory.mkdir(exist_ok=True)
        if source.suffix == '.flac':
            encoded = directory / f'{source.stem}.mp3'
            ffmpeg('-y', '-i', source, '-ar', '44100', '-ac', '2', '-map_metadata', '-1',
                   '-c:a', 'libmp3lame', '-b:a', '128k', encoded)
            source = encoded
        print(f'Paper profile: {source.stem}', flush=True)
        results.append({**measured_case(source, directory), 'source': origin})
    output = {
        'profile': 'n047-main-data-begin-region2-v1',
        'platform': platform.platform(),
        'interpretation': 'Threshold self-check uses the known vector and its calibration encode. '
                          'Re-encoded detection uses only the saved experimental key and candidate file.',
        'rows': results,
    }
    args.results.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps([
        [row['sample'], row['embedding']['payload_bits'], row['unchanged']['ber'],
         row['untampered_reencoded']['status'], row['local_mute_reencoded']['status']]
        for row in results
    ], indent=2))


if __name__ == '__main__':
    main()
