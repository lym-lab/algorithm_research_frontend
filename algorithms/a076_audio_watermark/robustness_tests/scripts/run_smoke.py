"""Small end-to-end test using only the repository's existing public demo."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from run_wechat_case import resolve

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default='auto')
    parser.add_argument('--ffprobe', default='auto')
    args = parser.parse_args()
    sample = ROOT.parents[2] / 'public/samples/a076_audio_watermark'
    work = ROOT / 'work' / datetime.now(timezone.utc).strftime('smoke_%Y%m%dT%H%M%S_%fZ')
    work.mkdir(parents=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/embed_samples.py'), str(sample / 'original.wav'),
                    str(sample / 'watermark.txt'), str(work / 'embedded')], check=True)
    cfg = {'adapter': str(ROOT / 'scripts/adapter_local.py'),
           'ffmpeg': resolve(args.ffmpeg, 'ffmpeg'), 'ffprobe': resolve(args.ffprobe, 'ffprobe'),
           'conditions': ['baseline', 'mp3_128'], 'output': str(work / 'runs'),
           'samples': [{'id': 'repository_demo', 'reference': str(sample / 'original.wav'),
                        'marked': str(work / 'embedded/marked.wav'), 'key': str(work / 'embedded/key.txt'),
                        'watermark_bits': str(sample / 'watermark.txt')}],
           'crops': [{'id': 'T04', 'start_sample': 441000, 'end_sample': 882000}]}
    config = work / 'config.json'
    config.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'scripts/run_attacks.py'), '--config', str(config)], check=True)
    table = next((work / 'runs').glob('*/results.csv'))
    with table.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    baseline = next(r for r in rows if r['condition'] == 'baseline')
    assert baseline['status'] == 'ok' and float(baseline['ber']) == 0
    assert all(r['status'] in {'ok', 'extraction_failed'} for r in rows)
    assert all(r['ber'] == '' for r in rows if r['status'] == 'extraction_failed')
    summary = {'passed': True, 'cases': [{'condition': r['condition'], 'status': r['status'], 'ber': r['ber']} for r in rows]}
    (work / 'smoke_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
