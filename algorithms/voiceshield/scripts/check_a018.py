"""只检验准备条件，不加载 checkpoint、不运行模型。"""
from pathlib import Path
import sys
import tarfile
import importlib

ROOT = Path(__file__).resolve().parents[1]
SIZE = 64389731  # Sony GitHub release/Models.tar.gz, 不是哈希校验


def archive_status(path):
    if not path.exists():
        return False, 'missing'
    n = path.stat().st_size
    if n != SIZE:
        return False, f'{n}/{SIZE} bytes ({n/SIZE:.2%})'
    with tarfile.open(path, 'r:gz') as archive:
        names = {m.name for m in archive if m.isfile() and m.size > 0}
    needed = [f'{model}/{file}' for model in ['16_khz/97561_iteration', '44_1_khz/73999_iteration']
              for file in ['enc_c.ckpt', 'dec_c.ckpt', 'dec_m_0.ckpt', 'hparams.yaml']]
    missing = [p for p in needed if not any(x == p or x.endswith('/'+p) for x in names)]
    return not missing, f'missing members: {missing}' if missing else 'size and names OK'


def ready_44k():
    import json, hashlib
    folder = ROOT / 'weights/A018/Models/44_1_khz/73999_iteration'
    index = json.loads((ROOT/'docs/a018-44k-tree.json').read_bytes())
    records = {Path(x['path']).name: x for x in index}
    for name in ('enc_c.ckpt','dec_c.ckpt','dec_m_0.ckpt','hparams.yaml'):
        path = folder/name
        if not path.is_file() or name not in records:
            return False
        entry = records[name]
        data = path.read_bytes()
        digest = hashlib.sha256(data) if 'lfs' in entry else hashlib.sha1(f'blob {len(data)}\0'.encode()+data)
        if digest.hexdigest() != entry.get('lfs',entry)['oid']:
            return False
    return True


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'projects/silentcipher/src'))
    print('Python:', sys.version.split()[0])
    ok = ready_44k()
    print('44.1k inference file hashes OK:', ok)
    for name in ['numpy', 'scipy', 'soundfile', 'librosa', 'torch', 'silentcipher']:
        try:
            module = importlib.import_module(name)
            print(name, getattr(module, '__version__', 'import OK'))
            if name == 'torch':
                print('CUDA available:', module.cuda.is_available())
        except Exception as error:
            print(name, type(error).__name__, str(error))
            ok = False
    sys.exit(0 if ok else 2)
