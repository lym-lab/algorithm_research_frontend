"""Run the author's mesure_ODG2 with aligned, independently decoded PCM channels."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from n047.paper import calibrate, protect


def run(folder, src):
    out = folder / 'odg'
    out.mkdir()
    source = folder / 'source.mp3'
    data = source.read_bytes()
    multi, _, stats = protect(data, calibrate(data, (folder / 'recode.mp3').read_bytes()))
    (out / 'multibit.mp3').write_bytes(multi)
    # The original function uses linear indexing on an Nx2 array up to N.
    # Supply each column in its own invocation to cover both channels.
    (out / 'mp3read.m').write_text("""function x=mp3read(name)
    fid=fopen([name '.pcm'],'rb','ieee-le'); assert(fid>=0);
    audio=fread(fid,[2,Inf],'double');
    fclose(fid);
    x=audio(str2double(getenv('N047_CHANNEL')),:)';
end
""")
    report = dict(multibit_payload=stats['payload_bits'], scores={})
    for name in ('source', 'marked', 'multibit', 'raw', 'recode'):
        mp3 = (out if name == 'multibit' else folder) / (name+'.mp3')
        pcm = out / (name+'.pcm')
        cmd = ['ffmpeg', '-v', 'error', '-xerror', '-i', str(mp3), '-ar', '44100', '-ac', '2',
               '-f', 'f64le', str(pcm)]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode or pcm.stat().st_size != (out/'source.pcm').stat().st_size:
            report['scores'][name] = {'skipped': 'decode failed or different PCM lengths'}
            continue
        report['stereo_samples'] = pcm.stat().st_size // 16
        scores = {}
        for channel in ('1','2'):
            ident = name+channel
            code = ("addpath(getenv('N047_UPSTREAM'), '-end'); "
                    f"score=mesure_ODG2('source','{name}'); "
                    f"dlmwrite('{ident}.txt',score,'precision','%.12g');")
            with (out / (ident+'.log')).open('w') as log:
                subprocess.run(['octave-cli', '-qf', '--eval', code], check=True, cwd=out,
                               env={**os.environ, 'N047_UPSTREAM': str(src), 'N047_CHANNEL': channel},
                               stdout=log, stderr=subprocess.STDOUT, timeout=240)
            score = float((out / (ident+'.txt')).read_text().strip())
            scores[channel] = score if math.isfinite(score) else None
        print(name, scores, flush=True)
        report['scores'][name] = scores
        (out/'odg.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--upstream', type=Path, default=Path('upstream/MP3tamperdetection'))
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    run(args.folder.resolve(), args.upstream.resolve())
