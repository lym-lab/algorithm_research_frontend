"""Download only the single-file inference subset. Verify Git blob IDs."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, base64, requests
ROOT = Path(__file__).resolve().parents[1]
REV = 'c7b0ae79bc647ce911a50b61262d3d0906185584'
REPO = 'yugwangyeol/Mimic-Blocker'
TARGET = ROOT/'projects/Mimic-Blocker'
FILES = ['README.md', 'requirements.txt', 'model/model.py', 'model/single_audio_inference.py', 'model/checkpoints/generator_hubert.pth', 'model/checkpoints/generator_wavlm.pth']


def get(path):
    item = entries[path]
    dest = TARGET / path
    def valid(data):
        return len(data)==item['size'] and hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['sha']
    if dest.exists():
        if not valid(dest.read_bytes()):
            raise ValueError('Local file differs, not overwriting: '+path)
        return True
    for api in (False, True):
        url = f'https://api.github.com/repos/{REPO}/git/blobs/{item["sha"]}' if api else f'https://raw.githubusercontent.com/{REPO}/{REV}/{path}'
        try:
            r = requests.get(url, timeout=(10, 25))
            r.raise_for_status()
            data = base64.b64decode(r.json()['content']) if api else r.content
            if valid(data):
                dest.parent.mkdir(exist_ok=True, parents=True)
                with dest.open('xb') as f:
                    f.write(data)
                print('Verified', path)
                return True
        except requests.RequestException as e:
            print(path, type(e).__name__)
    return False


if __name__ == '__main__':
    tree = json.loads((ROOT/'docs/a002-tree.json').read_bytes())
    if tree['sha'] != REV:
        raise ValueError('Unexpected revision')
    entries = {x['path']:x for x in tree['tree']}
    with ThreadPoolExecutor(3) as pool:
        results = list(pool.map(get, FILES))
    print(sum(results), '/', len(FILES))
    raise SystemExit(0 if all(results) else 2)
