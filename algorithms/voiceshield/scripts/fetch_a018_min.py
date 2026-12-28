"""Download only inference files, checked against hf-mirror's Sony/SilentCipher index."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, subprocess

SUB = '16_khz/97561_iteration'
DEST = Path(__file__).resolve().parents[1]/'weights/A018/Models'/SUB
EXPECTED = {
    'dec_c.ckpt': (2008794,'7581ba4e4282f88d15b972fd8b7cb45e280e7238837a5e4c8b009478a1784cd7'),
    'dec_m_0.ckpt': (9543554,'bf443c7298f6994284082c0039bf824c70560cd437869bf6f2643b1482fcba71'),
    'enc_c.ckpt': (170429,'b6473d71ddf69262a0cbe51aa833d47fad6ba36436e4434392e633069093bb27'),
    'hparams.yaml': (1556,'a5d7d441945f84f89dba103dcfd726e4d0e00119')}


def valid(file):
    size, oid = EXPECTED[file.name.removesuffix('.part')]
    if not file.exists() or file.stat().st_size != size:
        return False
    data = file.read_bytes()
    h = hashlib.sha256(data) if len(oid)==64 else hashlib.sha1(f'blob {size}\0'.encode()+data)
    return h.hexdigest() == oid


def get(name):
    file = DEST/name
    if file.exists():
        return valid(file)
    partial = DEST/(name+'.part')
    url = f'https://hf-mirror.com/Sony/SilentCipher/resolve/main/{SUB}/{name}'
    if not valid(partial):
        subprocess.run(['curl','-fsSL','--max-time','75','-C','-','-o',str(partial),url],check=False)
    if valid(partial):
        file.write_bytes(partial.read_bytes())
        return valid(file)
    return False


if __name__=='__main__':
    import sys, json
    if '--44k' in sys.argv:
        SUB = '44_1_khz/73999_iteration'
        DEST = Path(__file__).resolve().parents[1]/'weights/A018/Models'/SUB
        tree = json.loads((Path(__file__).resolve().parents[1]/'docs/a018-44k-tree.json').read_bytes())
        names = set(EXPECTED)
        EXPECTED = {Path(x['path']).name:(x['size'],x.get('lfs',x)['oid']) for x in tree if Path(x['path']).name in names}
        if set(EXPECTED)!=names: raise ValueError('missing metadata')
    DEST.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        result = dict(zip(EXPECTED,pool.map(get,EXPECTED)))
    print(result)
    raise SystemExit(0 if all(result.values()) else 2)
