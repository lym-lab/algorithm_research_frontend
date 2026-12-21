"""Additional sender calibration. Never substitute reference values at verification."""
from itertools import zip_longest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from n047.figure18 import add_coordinates, measure, receive
from n047.mp3 import stream_bounds
from n047.paper import calibrate, protect, recompress
from n047.watermark import put_bit
from scripts.experiment import ffmpeg, sample_paths, snr_db

ROOT = Path(__file__).resolve().parents[1]


def calibrate_marked(prepared, folder, limit=6):
    data = prepared.read_bytes()
    recoded = folder / 'calibration.mp3'
    recompress(prepared, recoded)
    pair = calibrate(data, recoded.read_bytes(), min_magnitude=3)
    _, key, _ = protect(data, pair)
    pool = [p for rank in zip_longest(*pair.candidate_sites) for p in rank if p is not None]
    lookup = {'positions': pool}
    add_coordinates(data, lookup)
    key['channels'] = lookup['channels']
    coords = dict(zip(pool, lookup['spectral_sites']))
    payload = key['reference_bits']
    spares = iter(pool[len(payload):])
    start = stream_bounds(data)[0]*8
    marked = folder / 'marked.mp3'
    history = []
    for attempt in range(limit):
        # Start over from unmarked input each time. Replacement selection depends
        # on carrier survival, not the desired bit value.
        output = bytearray(data)
        for position, bit in zip(key['positions'], payload):
            put_bit(output, start+position, bit == '1')
        key['spectral_sites'] = [coords[position] for position in key['positions']]
        marked.write_bytes(output)
        recompress(marked, recoded)
        received = receive(recoded.read_bytes())
        failures = [i for i, (frame, slot, line) in enumerate(key['spectral_sites'])
                    if frame >= len(received) or received[frame].long_signs.get((slot, line)) != int(payload[i])]
        history.append(len(failures))
        if not failures or attempt+1 == limit:
            break
        replacements = []
        for _ in failures:
            p = next(spares, None)
            if p is None:
                return marked, key, history
            replacements.append(p)
        for index, new in zip(failures, replacements):
            key['positions'][index] = new
    return marked, key, history


def run(source, folder):
    prepared = folder / 'prepared.mp3'
    ffmpeg('-y', '-i', source, '-ar', '44100', '-ac', '2', '-b:a', '128k',
           '-c:a', 'libmp3lame', '-map_metadata', '-1', prepared)
    marked, key, history = calibrate_marked(prepared, folder)
    result = {'sample': source.stem, 'failed_sites_per_pass': history,
              'snr_db': snr_db(prepared, marked), 'cases': {}}
    target = folder / 'received.mp3'
    for name, filters in [('repeat_calibration', None), ('pcm16', 'aformat=sample_fmts=s16'),
                          ('mute', "volume=0:enable='between(t,0.78,1.30)'")]:
        if filters is None:
            recompress(marked, target)
        else:
            ffmpeg('-y', '-i', marked, '-af', filters, '-ar', '44100', '-ac', '2',
                   '-c:a', 'libmp3lame', '-b:a', '128k', '-map_metadata', '-1', target)
        data = target.read_bytes()
        report = measure(data, receive(data), key)['spectral']
        if 'algorithm2' in report:
            report['algorithm2'].pop('intervals')
        result['cases'][name] = report
    return result


def main():
    cache = ROOT / '.audit/paper-sync-validation'
    cache.mkdir(exist_ok=True, parents=True)
    sources = sample_paths(cache, ROOT / 'upstream/MP3tamperdetection/classic15.mp3')
    sources += sample_paths(cache, None, speech_ids=(
        '1272-128104-0003', '1272-135031-0000', '1272-141231-0000'))
    results = []
    with TemporaryDirectory() as directory:
        for source, _ in sources:
            row = run(source, Path(directory))
            print(row['sample'], row['failed_sites_per_pass'],
                  [(k,v['missing'],v['wrong'],v['status']) for k,v in row['cases'].items()], flush=True)
            results.append(row)
    (ROOT / 'results/figure18_reselection.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
