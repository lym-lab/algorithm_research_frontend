"""Run the same registered example through one or more local VC configurations."""
import argparse
import json
from pathlib import Path
from urllib.parse import urljoin

import requests

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / 'public/samples/group_a036_voice_guard'
METHODS = ('vg', 'vg-full', 'vg-fast', 'vg-feedback', 'vg-adaptive')


def run(base, example, method):
    assets = {'defend_audio': 'input.wav'} if example == 'p225' else {
        'defend_audio': 'p234-input.wav', 'adv_audio': 'p226-content.wav'}
    params = dict(method='vg' if method == 'vg-full' else method,
                  fast_mode=method != 'vg-full', target_speaker=example, eps=.05, preserve_context=True)
    files = {key: (name, (SAMPLES / name).read_bytes(), 'audio/wav') for key, name in assets.items()}
    r = requests.post(base + 'process', files=files, timeout=7200,
                      data={'method_id': 'group_a036_voice_guard', 'parameters': json.dumps(params)})
    r.raise_for_status()
    result = r.json()
    meta = result['meta']
    dest = ROOT / 'outputs/comparison' / example / method / meta['job_id']
    dest.mkdir(parents=True, exist_ok=True)
    for item in result['artifacts']:
        url = urljoin(base, item['url'])
        if not url.startswith(base + 'files/'):
            raise ValueError('Unexpected artifact URL')
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        (dest / Path(item['filename']).name).write_bytes(response.content)
    scores = meta['similarities']
    if len(result['artifacts']) != 6 or any(scores.get(k) is None for k in ('original','defended','conv_clean','conv_def')):
        raise RuntimeError(f'Incomplete audio or ECAPA scores. Check {dest / "report.json"} and the server log.')
    print(result['message'])
    print('ECAPA (original -> protected):', scores['original'], '->', scores['defended'])
    print('ECAPA (VC before -> after):  ', scores['conv_clean'], '->', scores['conv_def'])
    print('Saved:', dest, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--example', choices=('p225', 'p234'), default='p225')
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['vg-fast'])
    args = parser.parse_args()
    base = f'http://127.0.0.1:{args.port}/'
    try:
        for method in args.methods:
            print(f'Running {args.example} / {method} ...', flush=True)
            run(base, args.example, method)
    except requests.ConnectionError:
        parser.error(f'Cannot reach {base}. Start local.py first and check --port.')
