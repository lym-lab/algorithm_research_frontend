"""Reproduce the supplied single WeChat-demo case and its AAC64 controls."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / 'platform_tests/wechat_public_demo_20261220'


def resolve(name, kind):
    if name == 'auto':
        if kind == 'ffmpeg' and importlib.util.find_spec('imageio_ffmpeg'):
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        if kind == 'ffprobe':
            spec = importlib.util.find_spec('ffmpeg')
            if spec and spec.origin:
                for filename in ['ffprobe.exe', 'ffprobe']:
                    file = Path(spec.origin).parent / 'binaries/bin' / filename
                    if file.is_file():
                        return str(file)
        name = kind
    path = Path(name)
    found = str(path.resolve()) if path.is_file() else shutil.which(name)
    if not found:
        raise ValueError(f'Executable not found: {name}')
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='auto')
    parser.add_argument('--ffprobe', default='auto')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    ffmpeg, ffprobe = resolve(args.ffmpeg, 'ffmpeg'), resolve(args.ffprobe, 'ffprobe')
    receipt = json.loads((CASE / 'receipt_manifest.json').read_text())
    for name, digest in receipt['file_sha256'].items():
        if hashlib.sha256((CASE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Supplied input changed: {name}')
    scratch = Path('work/wechat_case_replay').resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        temp = Path(temporary).resolve()
        if not temp.is_relative_to(scratch):
            raise ValueError('Scratch path outside intended directory')
        decoded = temp / 'redecoded.wav'
        command = [ffmpeg, '-nostdin', '-y', '-i', str(CASE / 'sample_from_wechat.mp4'),
                   '-vn', '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', str(decoded)]
        process = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', errors='replace', check=True)
        with wave.open(str(decoded)) as w:
            frames = w.getnframes()
            actual = w.readframes(frames)
        with wave.open(str(CASE / 'sample_from_wechat.wav')) as w:
            expected = w.readframes(w.getnframes())
        replay = {'decoded_frames': frames, 'pcm_identical_to_supplied_wav': actual == expected,
                  'decoded_pcm_sha256': hashlib.sha256(actual).hexdigest(), 'argv': command,
                  'decoder_stderr': process.stderr, 'before_video_available': (CASE / 'sample_to_wechat.mp4').exists()}
        (CASE / 'replay_input_verification.json').write_text(json.dumps(replay, indent=2), encoding='utf-8')
    if (CASE / 'sample_to_wechat.mp4').is_file():
        subprocess.run([sys.executable, str(ROOT / 'scripts/verify_wechat_before_after.py'),
                        '--ffmpeg', ffmpeg, '--ffprobe', ffprobe], check=True)
    for name in ['wechat.demo', 'wechat.controls']:
        cfg = json.loads((ROOT / f'config.{name}.portable.json').read_text())
        cfg.update(ffmpeg=ffmpeg, ffprobe=ffprobe)
        target = ROOT / f'config.{name}.local.json'
        target.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        if not args.verify_only:
            subprocess.run([sys.executable, str(ROOT / 'scripts/run_attacks.py'), '--config', str(target)], check=True)
    if not args.verify_only:
        subprocess.run([sys.executable, str(ROOT / 'scripts/collect_wechat_case.py')], check=True)
    print(json.dumps({'input_hashes_verified': True, 'pcm_equal': replay['pcm_identical_to_supplied_wav'],
                      'extraction_run': not args.verify_only}, indent=2))


if __name__ == '__main__':
    main()
