"""Independent framing checks on files produced by the Octave bridge."""
import argparse
import json
from pathlib import Path
import subprocess

from n047.mp3 import frames, MP3Error
from scripts.octave_compare import matlab_offsets


def verify(base):
    source = (base/'source.mp3').read_bytes()
    original = list(frames(source))
    result = {'ffmpeg': subprocess.check_output(['ffmpeg','-version'],text=True).splitlines()[0]}
    for name in ('source','raw','marked','recode','offsets/protected'):
        file = base/(name+'.mp3')
        data = file.read_bytes()
        row = {}
        if name != 'recode':
            changed = [f.offset for f in original if data[f.offset:f.offset+4] != source[f.offset:f.offset+4]]
            row['changed_headers'] = len(changed)
            if changed:
                i = changed[0]
                row.update(first_changed_header=i, before=source[i:i+4].hex(), after=data[i:i+4].hex())
        try:
            parsed = list(frames(data))
        except MP3Error as error:
            if name != 'raw':
                raise
            row['parse_error'] = str(error)
        else:
            row['parsed_frames'] = len(parsed)
            if name != 'raw':
                text = 'offsets/received' if name=='offsets/protected' else name
                offsets = list(map(int,(base/(text+'.txt')).read_text().split()))
                row['matches_octave'] = offsets == matlab_offsets(parsed)
                assert row['matches_octave']
        pcm = subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(file),'-f','f64le','-'],
                             capture_output=True)
        row.update(ffmpeg_returncode=pcm.returncode, stereo_samples=len(pcm.stdout)//16)
        result[name] = row
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.folder),indent=2))
