"""Reproduce all local B tasks; real WeChat transmission is an external input."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import importlib.util

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'inputs/real_audio.zip')
    parser.add_argument('--ffmpeg', default='auto')
    parser.add_argument('--ffprobe', default='auto')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--plot-python', default=sys.executable)
    parser.add_argument('--wechat-video', type=Path)
    args = parser.parse_args()

    def binary(name, kind):
        if name == 'auto':
            if kind == 'ffmpeg' and importlib.util.find_spec('imageio_ffmpeg'):
                import imageio_ffmpeg
                return imageio_ffmpeg.get_ffmpeg_exe()
            if kind == 'ffprobe':
                spec = importlib.util.find_spec('ffmpeg')
                if spec and spec.origin:
                    folder = Path(spec.origin).parent / 'binaries/bin'
                    for executable in ['ffprobe.exe', 'ffprobe']:
                        if (folder / executable).is_file():
                            return str(folder / executable)
            name = kind
        path = Path(name)
        if path.is_file():
            return str(path.resolve())
        found = shutil.which(name)
        if not found:
            raise ValueError(f'Executable not found: {name}')
        return found

    ffmpeg, ffprobe = binary(args.ffmpeg, 'ffmpeg'), binary(args.ffprobe, 'ffprobe')

    def run(script, *arguments, python=None):
        subprocess.run([python or sys.executable, '-u', str(ROOT / 'scripts' / script),
                        *map(str, arguments)], check=True)

    run('prepare_user_samples.py', '--archive', args.archive, '--ffmpeg', ffmpeg, '--ffprobe', ffprobe)
    configs = {}
    for name in ['real', 'variant', 'negative', 'variant.extended']:
        cfg = json.loads((ROOT / f'config.{name}.portable.json').read_text(encoding='utf-8'))
        cfg.update(ffmpeg=ffmpeg, ffprobe=ffprobe)
        target = ROOT / f'config.{name}.local.json'
        target.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
        configs[name] = target
    output = ROOT / 'runs_formal'
    before = set(output.glob('batch_*'))
    run('run_dataset.py', '--config', configs['real'], '--jobs', args.jobs)
    batches = set(output.glob('batch_*')) - before
    if len(batches) != 1:
        raise ValueError('Could not identify this formal batch uniquely')
    batch = batches.pop()
    run('aligned_feature_diagnostic.py', '--config', configs['real'])
    run('run_dataset.py', '--config', configs['variant'], '--jobs', args.jobs)
    run('run_dataset.py', '--config', configs['variant.extended'], '--jobs', args.jobs)
    run('run_attacks.py', '--config', configs['negative'])
    run('collect_formal_results.py', '--batch', batch, '--diagnose')
    run('collect_variant_results.py')
    run('collect_extended_variant.py')
    run('plot_results.py', python=args.plot_python)
    if (ROOT.parent / 'server.py').is_file():
        run('verify_http_integration.py')
    run('build_formal_report.py')
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', str(ROOT / 'tests'),
                    '-p', 'test_harness.py', '-v'], check=True)
    existing = set((ROOT / 'platform_tests').glob('a01_speech_prepare_*'))
    run('platform_video.py', 'prepare', '--ffmpeg', ffmpeg, '--ffprobe', ffprobe)
    created = set((ROOT / 'platform_tests').glob('a01_speech_prepare_*')) - existing
    if len(created) != 1:
        raise ValueError('Could not identify the prepared platform video')
    job = created.pop()
    config = job / 'config.json'
    cfg = json.loads(config.read_text(encoding='utf-8'))
    cfg.update(retain_intermediate_wavs=False, retain_crop_conditions=['local_video_control'], retain_crop_ids=['T04'])
    config.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    run('run_attacks.py', '--config', config)
    if args.wechat_video:
        existing = set((ROOT / 'platform_tests').glob('a01_speech_receive_*'))
        run('platform_video.py', 'receive', '--video', args.wechat_video, '--ffmpeg', ffmpeg, '--ffprobe', ffprobe)
        created = set((ROOT / 'platform_tests').glob('a01_speech_receive_*')) - existing
        if len(created) != 1:
            raise ValueError('Could not identify received video job')
        run('run_attacks.py', '--config', created.pop() / 'config.json')
    elif (ROOT / 'platform_tests/wechat_public_demo_20261220/receipt_manifest.json').exists():
        run('run_wechat_case.py', '--ffmpeg', ffmpeg, '--ffprobe', ffprobe)
    # Rebuild the report after platform controls are available.
    run('build_formal_report.py')
    print('Completed local workflow:', ROOT)
    if not args.wechat_video and not (ROOT / 'platform_tests/wechat_public_demo_20261220/receipt_manifest.json').exists():
        print('Actual saved WeChat input not supplied; no platform result was fabricated.')


if __name__ == '__main__':
    main()
