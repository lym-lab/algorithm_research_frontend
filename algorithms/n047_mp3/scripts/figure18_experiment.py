"""Rebuild already registered v1 cases over a predeclared PCM cut grid."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from n047.figure18 import add_coordinates, measure, raw_decode, receive, trial
from n047.mp3 import MP3Error
from n047.paper import calibrate, protect
from scripts.experiment import ffmpeg

ROOT = Path(__file__).resolve().parents[1]
CUTS = (0, 1, 10, 576, 1105, 1152)


def run_sample(src, work, sample):
    work.mkdir(parents=True, exist_ok=True)
    original = src / (sample + '.mp3') if sample != 'classic15' else ROOT / 'upstream/MP3tamperdetection/classic15.mp3'
    data = original.read_bytes()
    calibration = calibrate(data, (src / 'calibration.mp3').read_bytes())
    try:
        protect(data, calibration, one_bit_per_frame=True)
    except MP3Error as exc:
        if '每帧 1 位' not in str(exc):
            raise
        strict = str(exc)
    else:
        strict = 'ok'
    marked, key, stats = protect(data, calibration)
    if marked != (src / 'protected.mp3').read_bytes():
        raise ValueError('v1 fixture does not match freshly embedded MP3')
    add_coordinates(data, key)
    (work / 'experiment.key').write_text(json.dumps(key), encoding='utf-8')
    item = {'sample': sample, 'capacity': stats, 'one_bit': strict, 'cases': []}
    for scenario, filename in [('unchanged', 'protected.mp3'), ('benign', 'protected-reencoded.mp3'),
                               ('mute', 'protected-mute-reencoded.mp3')]:
        received = (src / filename).read_bytes()
        audio = receive(received)
        pcm = raw_decode(received, audio)
        case = {'scenario': scenario, 'frames': len(audio), 'before': measure(received, audio, key), 'trials': []}
        for cut in ((0,) if scenario == 'unchanged' else CUTS):
            start = perf_counter()
            reconstructed, report = trial(received, audio, pcm, key, cut)
            path = work / f'{scenario}-{cut}.mp3'
            path.write_bytes(reconstructed)
            ffmpeg('-i', path, '-f', 'null', '-')
            report['runtime_s'] = round(perf_counter()-start, 4)
            case['trials'].append(report)
            physical, spectral = report['physical'], report['spectral']
            print(sample, scenario, cut, 'bytes', report['changed_bytes'], 'physical NC',
                  round(physical.get('nc', -1), 5), 'spectral missing/wrong',
                  spectral['missing'], spectral['wrong'], flush=True)
        item['cases'].append(case)
    return item


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=ROOT / '.audit/paper-validation')
    parser.add_argument('--work', type=Path, default=ROOT / '.audit/figure18')
    parser.add_argument('--results', type=Path, default=ROOT / 'results/figure18.json')
    args = parser.parse_args()
    samples = ['1272-128104-0000', '1272-128104-0001', '1272-128104-0002', 'classic15']
    output = {'python': platform.python_version(), 'numpy': np.__version__,
              'ffmpeg': ffmpeg('-version').decode().splitlines()[0],
              'cuts': CUTS, 'units': 'raw PCM samples per channel from start',
              'rows': [run_sample(args.source / s, args.work / s, s) for s in samples]}
    args.results.parent.mkdir(exist_ok=True, parents=True)
    args.results.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
