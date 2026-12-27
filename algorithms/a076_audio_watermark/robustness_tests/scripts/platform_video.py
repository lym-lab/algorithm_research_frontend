"""Prepare a WeChat handoff video, or inspect a received real platform video.

Preparing a local video is not a WeChat test. Only receive mode creates a
platform condition; the caller must supply the actual downloaded video.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'receive'])
    parser.add_argument('--sample', default='a01_speech')
    parser.add_argument('--video', type=Path)
    parser.add_argument('--ffmpeg', required=True)
    parser.add_argument('--ffprobe', required=True)
    args = parser.parse_args()
    for name in ['ffmpeg', 'ffprobe']:
        supplied = getattr(args, name)
        resolved = str(Path(supplied).resolve()) if Path(supplied).is_file() else shutil.which(supplied)
        if not resolved:
            raise ValueError(f'Executable not found: {supplied}')
        setattr(args, name, resolved)
    samples = json.loads((ROOT / 'real_samples_manifest.json').read_text(encoding='utf-8'))
    sample = next(s for s in samples if s['id'] == args.sample)
    job = ROOT / 'platform_tests' / (args.sample + '_' + args.mode + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    job.mkdir(parents=True)
    commands = []

    def command(argv):
        result = subprocess.run([str(a) for a in argv], capture_output=True, text=True,
                                encoding='utf-8', errors='replace', timeout=300)
        commands.append({'argv': [str(a) for a in argv], 'returncode': result.returncode,
                         'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    if args.mode == 'prepare':
        from PIL import Image, ImageDraw, ImageFont
        bits = ''.join((ROOT / sample['watermark_bits']).read_text().split())
        watermark = Image.frombytes('L', (64, 64), bytes(255 * int(b) for b in bits))
        watermark = watermark.resize((192, 192), Image.Resampling.NEAREST).convert('RGB')
        canvas = Image.new('RGB', (640, 360), '#f5f7fa')
        canvas.paste(watermark, (24, 120))
        draw = ImageDraw.Draw(canvas)
        font_file = Path('C:/Windows/Fonts/segoeui.ttf')
        font = ImageFont.truetype(str(font_file), 28) if font_file.exists() else ImageFont.load_default(size=28)
        small = ImageFont.truetype(str(font_file), 18) if font_file.exists() else ImageFont.load_default(size=18)
        draw.text((24, 30), 'A076 Watermark Platform Test', fill='#17263c', font=font)
        draw.text((245, 135), args.sample, fill='#17263c', font=small)
        draw.text((245, 175), '30-second marked audio', fill='#17263c', font=small)
        draw.text((245, 215), 'Send as WeChat VIDEO', fill='#17263c', font=small)
        draw.text((245, 255), 'Save received video unchanged', fill='#17263c', font=small)
        image = job / 'static_frame.png'
        canvas.save(image)
        video = job / 'outgoing_video.mp4'
        command([args.ffmpeg, '-nostdin', '-y', '-loop', '1', '-framerate', '25', '-i', image,
                 '-i', ROOT / sample['marked'], '-t', '30', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                 '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', video])
        condition = 'local_video_control'
    else:
        if args.video is None or not args.video.is_file():
            raise ValueError('Supply the actual video saved after WeChat processing via --video')
        video = job / ('received_video' + args.video.suffix)
        shutil.copy2(args.video, video)
        condition = 'platform'
    for name, file in [('marked_input', ROOT / sample['marked']), ('video', video)]:
        result = command([args.ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', file])
        (job / (name + '.ffprobe.json')).write_text(result, encoding='utf-8')
    decoded = job / 'decoded_audio.wav'
    command([args.ffmpeg, '-nostdin', '-y', '-i', video, '-vn', '-ac', '1', '-ar', '44100', '-c:a', 'pcm_s16le', decoded])
    config = json.loads((ROOT / 'config.real.portable.json').read_text(encoding='utf-8'))
    entry = {k: str((ROOT / sample[k]).resolve()) for k in ['reference', 'marked', 'key', 'watermark_bits']}
    entry.update(id=args.sample, platform_wav=str(decoded.resolve()))
    config.update(adapter=str(ROOT / 'scripts/adapter_local.py'), samples=[entry], conditions=[condition],
                  ffmpeg=str(Path(args.ffmpeg).resolve()), ffprobe=str(Path(args.ffprobe).resolve()),
                  output=str(job / 'results'))
    (job / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (job / 'commands.json').write_text(json.dumps(commands, indent=2), encoding='utf-8')
    metadata = {'mode': args.mode, 'condition': condition, 'video_sha256': hashlib.sha256(video.read_bytes()).hexdigest(),
                'wechat_transmission_performed_by_this_script': False,
                'received_file_claimed_as_wechat_output': args.mode == 'receive'}
    (job / 'platform_manifest.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Prepared:', job)
    print('Next extraction config:', job / 'config.json')


if __name__ == '__main__':
    main()
