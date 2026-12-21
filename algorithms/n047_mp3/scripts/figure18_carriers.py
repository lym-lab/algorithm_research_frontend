"""Controlled change to the minimum quantized magnitude, no FEC or RMS key."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from n047.figure18 import add_coordinates, measure, raw_decode, receive, trial
from n047.mp3 import MP3Error
from n047.paper import calibrate, protect, recompress
from scripts.experiment import ffmpeg, snr_db

ROOT = Path(__file__).resolve().parents[1]


def compare(source, folder):
    prepared = folder / 'prepared.mp3'
    ffmpeg('-y', '-i', source, '-ar', '44100', '-ac', '2', '-b:a', '128k',
           '-c:a', 'libmp3lame', '-map_metadata', '-1', prepared)
    calibration = folder / 'calibration.mp3'
    recompress(prepared, calibration)
    data, double = prepared.read_bytes(), calibration.read_bytes()
    for minimum in (1, 3):
        stage = calibrate(data, double, min_magnitude=minimum)
        row = {'sample': source.stem, 'minimum': minimum, 'candidate_bits': sum(map(len,stage.candidate_sites))}
        try:
            marked, key, stats = protect(data, stage)
        except MP3Error as error:
            yield {**row, 'capacity_error': str(error)}
            continue
        add_coordinates(data, key)
        path = folder / 'marked.mp3'
        path.write_bytes(marked)
        recode = folder / 'recode.mp3'
        recompress(path, recode)
        received = recode.read_bytes()
        audio = receive(received)
        before = measure(received, audio, key)
        _, after = trial(received, audio, raw_decode(received, audio), key, 0)
        for report in (before, after):
            for mode in ('spectral', 'physical'):
                if 'algorithm2' in report[mode]:
                    report[mode]['algorithm2'].pop('intervals')
        yield {**row, 'bits': stats['payload_bits'], 'snr_db': snr_db(prepared, path),
               'transcoded': before, 'reconstructed': after}


def main():
    from scripts.experiment import sample_paths
    cache = ROOT / '.audit/paper-validation'
    cache.mkdir(exist_ok=True, parents=True)
    sources = sample_paths(cache, ROOT / 'upstream/MP3tamperdetection/classic15.mp3')
    result = []
    with TemporaryDirectory() as directory:
        for path, _ in sources:
            for row in compare(path, Path(directory)):
                print(row['sample'], row['minimum'], row.get('snr_db'),
                      row.get('reconstructed', {}).get('spectral', row.get('capacity_error')), flush=True)
                result.append(row)
    (ROOT / 'results/figure18_carriers.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
