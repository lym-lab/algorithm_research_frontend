"""Send the complete Extractfeatures output through the upstream bit writer."""
from itertools import zip_longest
import json
import os
from pathlib import Path
import argparse
import subprocess

from n047.mp3 import frames, stream_bounds
from n047.paper import calibrate, huffman_lengths, encode_features, decode_features, normalized_correlation
from n047.watermark import bit_value, put_bit
from scripts.octave_compare import matlab_offsets


def offset_codes(features):
    """Canonical codes for the large MATLAB position alphabet, including Info."""
    code = prev = 0
    codes = {}
    for value, width in sorted(huffman_lengths(features).items(), key=lambda p: (p[1], p[0])):
        code <<= width - prev
        codes[value] = (code, width)
        code += 1
        prev = width
    return codes


DRIVER = """
addpath(getenv('N047_UPSTREAM'), '-end');
load('../data.mat', 'index_bg_region', 'bg_region');
indice1=dlmread('sites.txt');
payload=dlmread('bits.txt')';
fid=fopen('../source.mp3','rb');
x1=reshape(uint8(dec2bin(fread(fid, Inf, '*uint8'),8)' - '0'), 1, []);
fclose(fid);
% tab_len_frame is requested by load but never used by insertion_feature.
tab_len_frame=[];
save data.mat index_bg_region bg_region indice1 tab_len_frame
tic;
[marked, tab]=insertion_feature('../source.mp3', x1, 'protected.mp3', payload, []);
dlmwrite('key.txt',tab(:),'precision','%d');
features=Extractfeatures('protected.mp3');
dlmwrite('received.txt',features(:),'precision','%d');
"""


def readints(path):
    return list(map(int, path.read_text().split()))


def run(base, src):
    import shutil
    out = base / 'offsets'
    out.mkdir()
    for name in ('Openmp3Write.m', 'insertion_feature.m', 'Extractfeatures.m'):
        shutil.copyfile(base / name, out / name)
    (out/'driver.m').write_text(DRIVER)
    source = (base/'source.mp3').read_bytes()
    features = readints(base/'source.txt')
    assert features == matlab_offsets(list(frames(source)))
    codes = offset_codes(features)
    bits = encode_features(features, codes)
    pair = calibrate(source, (base/'recode.mp3').read_bytes())
    start = 8*stream_bounds(source)[0]
    positions = [start+p+1 for rank in zip_longest(*pair.candidate_sites)
                 for p in rank if p is not None][:len(bits)]
    if len(positions) != len(bits):
        raise ValueError('Insufficient region-2 capacity')
    expected = bytearray(source)
    for p, b in zip(positions, bits):
        put_bit(expected, p-1, b == '1')
    (out/'sites.txt').write_text(''.join(f'{p}\n' for p in positions))
    (out/'bits.txt').write_text('\n'.join(bits)+'\n')
    (out/'codes.json').write_text(json.dumps(codes))
    with (out/'octave.log').open('w') as log:
        subprocess.run(['octave-cli', '-qf', 'driver.m'], cwd=out, check=True,
                       env={**os.environ, 'N047_UPSTREAM': str(src)}, stdout=log,
                       stderr=subprocess.STDOUT, timeout=600)
    table = readints(out/'key.txt')
    assert positions == table
    protected = out/'protected.mp3'
    output = protected.read_bytes()
    assert output == expected
    subprocess.run(['ffmpeg','-v','error','-xerror','-i', str(protected),'-f','null','-'],check=True)
    actual = readints(out/'received.txt')
    received = ''.join(str(bit_value(output, p-1)) for p in table)
    decoded = decode_features(received, codes, len(actual))
    assert decoded == features == actual
    summary = dict(returned_features=len(features), distinct_offsets=len(codes),
                   huffman_bits=len(bits), audio_frames=len(pair.original_features),
                   byte_identical_to_python=output == expected, decoded_by_ffmpeg=True,
                   recovered_offsets_equal_octave=decoded == actual,
                   changed_bits=sum((a^b).bit_count() for a,b in zip(source,output)),
                   matches_by_sorted_dictionary=sorted(codes) == features,
                   cases={})
    for scenario, filters in [('unchanged', None), ('benign', []),
                               ('mute', ['-af', "volume=0:enable='between(t,0.78,1.30)'"])]:
        path = protected
        if filters is not None:
            path = out/(scenario+'.mp3')
            subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(protected),*filters,
                            '-c:a','libmp3lame','-b:a','128k','-map_metadata','-1',str(path)],check=True)
        data = path.read_bytes()
        delta = stream_bounds(data)[0]*8-start
        observed = ''.join(str(bit_value(data, p-1+delta)) for p in table)
        errors = sum(a != b for a,b in zip(observed,bits))
        try:
            extracted = decode_features(observed, codes, len(features))
        except ValueError:
            extracted = None
        summary['cases'][scenario] = dict(nc=normalized_correlation(bits,observed),
                                           wrong=errors, exact=extracted == features)
    print(summary)
    (out/'results.json').write_text(json.dumps(summary, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', type=Path, default=Path('upstream/MP3tamperdetection'))
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    run(args.folder.resolve(), args.upstream.resolve())
