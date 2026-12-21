"""Measure one-bit feasibility and probe the paper's unspecified checksum."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

from n047.checksum import embed, inspect, parity, possible_originals, PROFILE
from n047.figure18 import receive
from n047.mp3 import frames
from n047.paper import calibrate, huffman_lengths, recompress
from scripts.experiment import ffmpeg, sample_paths, snr_db
from scripts.octave_compare import matlab_offsets
from scripts.paper_sync_experiment import EDITS, edited_pcm, encoder_skip, wav_file

ROOT = Path(__file__).resolve().parents[1]
EDIT = (0.78, 1.30)


def cost(values):
    lens = huffman_lengths(values)
    return sum(lens[v] for v in values)


def capacity(data, pair):
    x, y = pair.original_features, pair.recompressed_features
    offsets = matlab_offsets(list(frames(data)))
    if len(offsets) == len(x)+1:
        offsets = offsets[1:]
    assert len(offsets) == len(x) == len(y)
    grouped = defaultdict(list)
    options = Counter()
    for a, b in zip(x, y):
        d = abs(a-b)
        grouped[d].append(a)
        possible = possible_originals(b, d, parity(a))
        assert a in possible
        options[len(possible)] += 1
    return dict(frames=len(x), eligible=sum(bool(sites) for sites in pair.candidate_sites),
                pointer_bits=cost(x), offset_bits=cost(offsets),
                pointer_symbols=len(set(x)), offset_symbols=len(set(offsets)),
                conditional_bits=sum(cost(v) for v in grouped.values() if len(set(v)) > 1),
                threshold_groups=len(grouped), ideal_ambiguous=options[2])


def evaluate(data, key, pair, scenario, skip):
    audio = receive(data)
    result = inspect(audio, key, recoded=scenario not in ('unchanged', 'plain'))
    if 'reason' in result:
        return result
    # Ground truth is only accessed after the detector has returned its verdict.
    wrong = 0
    for i, slot, line in key['spectral_sites']:
        bit = audio[i].long_signs.get((slot, line))
        wrong += int(bit is not None and bit != parity(pair.original_features[i]))
    result['bit_errors'] = wrong
    result['exact'] = not (wrong or result['missing'])
    suspect = {i for r in result.pop('intervals') for i in range(r['frame_start'], r['frame_end_exclusive'])}
    if scenario in EDITS:
        a, b = (round(t*key['sample_rate']) + skip for t in EDIT)
        truth = set(range(a//1152, (b+1151)//1152))
        result.update(intersection=len(truth & suspect), truth_frames=len(truth),
                      frame_iou=len(truth & suspect)/len(truth | suspect))
    if scenario == 'unchanged':
        assert result['exact'] and not suspect
        assert [f.main_data_begin for f in audio] == pair.original_features
    return result


def run(src, donor, path):
    path.mkdir(exist_ok=True, parents=True)
    original = path / 'prepared.mp3'
    marked = path / 'protected.mp3'
    calibration = path / 'calibration.mp3'
    ffmpeg('-y', '-i', src, '-ar', 44100, '-ac', 2, '-c:a', 'libmp3lame',
           '-b:a', '128k', '-map_metadata', -1, original)
    started = perf_counter()
    recompress(original, calibration)
    data = original.read_bytes()
    pair = calibrate(data, calibration.read_bytes())
    output, key = embed(data, pair)
    elapsed = perf_counter()-started
    marked.write_bytes(output)
    (path / 'test.key').write_text(json.dumps(key))
    stats = dict(sample=src.stem, capacity=capacity(data, pair), snr_db=snr_db(original, marked),
                 embed_s=elapsed, key_bytes=(path / 'test.key').stat().st_size, cases={})
    normal = path / 'reencoded.mp3'
    recompress(marked, normal)
    pcm = ffmpeg('-i', marked, '-f', 's16le', '-')
    other = ffmpeg('-i', donor, '-ar', 44100, '-ac', 2, '-f', 's16le', '-')
    left, right = (4 * round(t*44100) for t in EDIT)
    assert right < len(pcm) and right-left <= len(other)
    paths = [('plain', original), ('unchanged', marked), ('benign', normal)]
    for scenario in ('pcm16', *EDITS):
        audio = pcm if scenario == 'pcm16' else edited_pcm(pcm, left, right, scenario, other)
        target = path / (scenario+'.mp3')
        wav_file(path / 'control.wav', audio, 44100, 2)
        ffmpeg('-y', '-i', path / 'control.wav', '-c:a', 'libmp3lame', '-b:a', '128k',
               '-map_metadata', -1, target)
        paths.append((scenario, target))
    for scenario, file in paths:
        ffmpeg('-i', file, '-f', 'null', '-')
        stats['cases'][scenario] = evaluate(file.read_bytes(), key, pair, scenario, encoder_skip(file))
    return stats


def main():
    cache = ROOT / '.audit/paper-sync-validation'
    cache.mkdir(parents=True, exist_ok=True)
    sources = sample_paths(cache, ROOT / 'upstream/MP3tamperdetection/classic15.mp3')
    sources += sample_paths(cache, None, speech_ids=(
        '1272-128104-0003', '1272-135031-0000', '1272-141231-0000'))
    experiment = dict(profile=PROFILE, edit_seconds=EDIT, python=platform.python_version(),
                      environment=platform.platform(), ffmpeg=subprocess.check_output(
                          ['ffmpeg', '-version'], text=True).splitlines()[0], rows=[])
    for i, (src, _) in enumerate(sources):
        row = run(src, sources[(i+1)%len(sources)][0], ROOT / '.audit/checksum' / src.stem)
        print(row['sample'], row['capacity'], [v['status'] for v in row['cases'].values()], flush=True)
        experiment['rows'].append(row)
    (ROOT / 'results/checksum.json').write_text(json.dumps(experiment, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
