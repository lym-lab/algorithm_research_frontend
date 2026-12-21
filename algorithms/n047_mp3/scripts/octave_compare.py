"""Execute upstream MATLAB functions in an isolated folder under GNU Octave."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from n047.mp3 import frames, stream_bounds
from n047.paper import calibrate, recompress
from n047.watermark import bit_value, put_bit


def matlab_offsets(audio):
    """Extractfeatures.m:248-264 on stereo MPEG-1, retaining the Info frame."""
    removed = 0
    offsets = []
    for f in audio:
        if f.channels != 2:
            raise ValueError('Extractfeatures requires stereo')
        header = f.offset - removed
        overhead = f.end - f.offset - (len(f.main) - f.main_data_begin)
        if f.main_data_begin:
            offsets.append(1 + 8 * (header - f.main_data_begin))
            removed += overhead
        else:
            offsets.append(1 + 8 * (header + overhead))
    return offsets


DRIVER = """
addpath(getenv('N047_UPSTREAM'), '-end');
disp(version);
[bg_region, tab_len_frame, index_bg_region, count, iter, x1, indice1] = detect_region('source.mp3',[],[],[],[]);
dlmwrite('candidates.txt', indice1(:), 'precision', '%d');
payload = dlmread('payload.txt')';
save data.mat index_bg_region bg_region indice1 tab_len_frame
tic;
[raw, tab] = insertion_feature('source.mp3', x1, 'raw.mp3', payload, []);
dlmwrite('rawtab.txt', tab(:), 'precision', '%d');
indice1 = dlmread('selected.txt');
save data.mat index_bg_region bg_region indice1 tab_len_frame
tic;
[marked, tab] = insertion_feature('source.mp3', x1, 'marked.mp3', payload, []);
dlmwrite('table.txt', tab(:), 'precision', '%d');
for name = {'source','marked','recode'}
  values = Extractfeatures([name{1} '.mp3']);
  dlmwrite([name{1} '.txt'], values(:), 'precision', '%d');
end
"""

READ = """b = fread(fid, Inf, '*uint8')';
    fclose(fid);
    x = reshape(uint8(dec2bin(b,8)' - '0'), 1, []);"""
WRITE = """assert(mod(numel(y),8)==0 && all(y==0 | y==1));
    bytes = uint8((2.^(7:-1:0))*double(reshape(y,8,[])));
    assert(fwrite(fid1,bytes,'uint8') == numel(bytes));
    assert(fclose(fid1) == 0);"""


def adapt(src, out):
    hashes = {}
    for stem in ('detect_region', 'Extractfeatures', 'insertion_feature'):
        name = stem + '.m'
        data = (src / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        lines = data.decode('latin1').splitlines()
        edits = 0
        for idx, line in enumerate(lines):
            if "fread(fid, 'ubit1')" in line:
                lines[idx] = READ if stem == 'Extractfeatures' else READ.replace('fclose(fid);', '')
                edits += 1
            if "fwrite(fid1,y,'ubit1')" in line:
                lines[idx] = WRITE
                edits += 1
        if edits != 1:
            raise ValueError(f'Unexpected upstream version: {name}')
        (out / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out / 'Openmp3Write.m').write_text(
        "function fid=Openmp3Write(name)\n fid=fopen(name,'wb','ieee-be'); assert(fid>=0);\nend\n")
    (out / 'run_check.m').write_text(DRIVER)
    return hashes


def run(src, out, seconds):
    import os
    out.mkdir(parents=True, exist_ok=False)
    result = {'upstream_sha256': adapt(src, out), 'seconds_requested': seconds}
    source, recode = out / 'source.mp3', out / 'recode.mp3'
    subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(src / 'classic15.mp3'),
                    '-t', str(seconds), '-ar', '44100', '-ac', '2', '-c:a', 'libmp3lame',
                    '-b:a', '128k', '-map_metadata', '-1', str(source)], check=True)
    recompress(source, recode)
    data = source.read_bytes()
    pair = calibrate(data, recode.read_bytes())
    origin = stream_bounds(data)[0]*8
    chosen = [(origin + sites[0] + 1, n.bit_count() % 2)
              for n, sites in zip(pair.original_features, pair.candidate_sites) if sites]
    if not chosen:
        raise ValueError('No eligible region2 carriers')
    for label, column in zip(('selected', 'payload'), zip(*chosen)):
        (out / (label + '.txt')).write_text(''.join(f'{v}\n' for v in column))
    with (out / 'octave.log').open('w') as log:
        subprocess.run(['octave-cli', '-qf', 'run_check.m'], cwd=out, check=True,
                       env={**os.environ, 'N047_UPSTREAM': str(src)}, stdout=log,
                       stderr=subprocess.STDOUT, timeout=900)

    def ints(label):
        return list(map(int, (out / (label + '.txt')).read_text().split()))

    def check(path):
        proc = subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path),
                               '-f', 'null', '-'], capture_output=True)
        return proc.returncode == 0, proc.stderr.decode(errors='replace')[:240]

    audio = list(frames(data, region2_details=True))
    valid = {1 + f.main_byte_offsets[c.logical_sign_bit//8]*8 + c.logical_sign_bit%8
             for f in audio for c in f.region2.values()}
    candidates = ints('candidates')
    result.update(audio_frames=len(pair.original_features), payload_bits=len(chosen),
                  original_candidates=len(candidates), valid_region2_signs=len(valid),
                  original_hits=sum(p in valid for p in candidates))
    for name, table in [('raw', 'rawtab'), ('marked', 'table')]:
        positions = ints(table)
        observed = (out / (name+'.mp3')).read_bytes()
        expected = bytearray(data)
        for pos, (_, bit) in zip(positions, chosen, strict=True):
            put_bit(expected, pos-1, bit)
        ok, error = check(out / (name+'.mp3'))
        result[name] = dict(byte_identical_to_python=observed == expected, decodable=ok,
                            error=error, size_bytes=len(observed),
                            written_region2_signs=sum(p in valid for p in positions),
                            changed_bits=sum((a^b).bit_count() for a,b in zip(observed, data)),
                            bit_errors=sum(bit_value(observed, p-1) != b
                                           for p, (_, b) in zip(positions, chosen)))
    assert ints('table') == [p for p, _ in chosen]
    for name in ('source', 'marked', 'recode'):
        a = list(frames((out / (name+'.mp3')).read_bytes()))
        values = ints(name)
        predicted = matlab_offsets(a)
        pointers = [f.main_data_begin for f in a]
        result[name+'_features'] = dict(frames_including_info=len(a), returned=len(values),
                                        matches_offsets=values == predicted,
                                        matches_pointers=values == pointers,
                                        first_offsets=values[:6], first_pointers=pointers[:6])
    result['marked_features_unchanged'] = ints('source') == ints('marked')
    report = json.dumps(result, indent=2) + '\n'
    (out / 'comparison.json').write_text(report)
    print(report)
    assert result['marked']['byte_identical_to_python'] and result['marked']['decodable']
    assert result['marked']['bit_errors'] == 0 and result['marked_features_unchanged']
    assert all(result[n+'_features']['matches_offsets'] for n in ('source', 'marked', 'recode'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', type=Path, default=Path('upstream/MP3tamperdetection'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=2)
    args = parser.parse_args()
    run(args.upstream.resolve(), args.out.resolve(), args.seconds)
