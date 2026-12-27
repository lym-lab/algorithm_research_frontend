"""Full-length, assumed-aligned DIRECT extraction diagnostic, not crop recovery.

The primary method's failed recovery still has no BER. This separate diagnostic
uses watermark.extract on the full decoded signal and explicitly assumes frame
zero alignment. No original watermark is passed into the extraction function.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'algorithm_source'))
from watermark import read_wav, read_bits, extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, default=Path('work/aligned_feature_scratch'))
    args = parser.parse_args()
    cfg_path = args.config.resolve()
    base = cfg_path.parent
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    dest = ROOT / 'diagnostics/aligned_feature'
    dest.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)
    commands = []

    def command(argv):
        result = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=300)
        commands.append({'argv': [str(a) for a in argv], 'returncode': result.returncode,
                         'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode:
            raise RuntimeError(result.stderr)

    rows = []
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        temp = Path(temp)
        for sample in cfg['samples']:
            reference = read_wav(base / sample['reference'])
            for condition in cfg['conditions']:
                if condition in {'platform', 'local_video_control'}:
                    continue
                marked_path = base / sample['marked']
                encoded_sha256 = None
                if condition == 'baseline':
                    decoded = marked_path
                else:
                    kind, rate = condition.split('_')
                    encoded = temp / ('encoded.mp3' if kind == 'mp3' else 'encoded.m4a' if kind == 'aac' else 'downsampled.wav')
                    options = ['-ac', '1', '-ar', '44100']
                    if kind in {'mp3', 'aac'}:
                        options += ['-c:a', 'libmp3lame' if kind == 'mp3' else 'aac', '-b:a', rate + 'k']
                    else:
                        options = ['-ac', '1', '-ar', rate, '-c:a', 'pcm_s16le']
                    command([cfg['ffmpeg'], '-nostdin', '-y', '-hide_banner', '-i', marked_path, '-vn'] + options + [encoded])
                    encoded_sha256 = hashlib.sha256(encoded.read_bytes()).hexdigest()
                    decoded = temp / 'decoded.wav'
                    command([cfg['ffmpeg'], '-nostdin', '-y', '-hide_banner', '-i', encoded, '-vn',
                             '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', decoded])
                signal = read_wav(decoded)
                row = {'sample': sample['id'], 'condition': condition, 'alignment_assumption': 'frame_zero',
                       'decoded_samples': len(signal), 'reference_samples': len(reference),
                       'tail_samples_discarded': max(0, len(signal) - len(reference)),
                       'status': 'too_short' if len(signal) < len(reference) else 'measured',
                       'direct_error_bits': '', 'aligned_direct_ber': '', 'encoded_sha256': encoded_sha256}
                if len(signal) >= len(reference):
                    recovered = extract(reference, signal[:len(reference)])
                    # Compare only after extraction. No truth was passed above.
                    errors = int(np.count_nonzero(recovered != read_bits(base / sample['watermark_bits'])))
                    row.update(direct_error_bits=errors, aligned_direct_ber=errors / 4096)
                    (dest / (sample['id'] + '_' + condition + '.json')).write_text(
                        json.dumps({'diagnostic_only': True, 'row': row,
                                    'recovered_direct_bits': ''.join(str(int(b)) for b in recovered)}, indent=2), encoding='utf-8')
                rows.append(row)
                print(sample['id'], condition, row['aligned_direct_ber'], flush=True)
    with (dest / 'aligned_direct_ber.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest / 'commands.json').write_text(json.dumps(commands, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
