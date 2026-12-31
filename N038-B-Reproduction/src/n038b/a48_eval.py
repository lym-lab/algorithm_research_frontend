"""Read-only evaluation access to the 41 original recordings, separate from training."""
import json
import io
from scipy.io import wavfile
from .a48_data import ROOT, OUT, require, prepare_audio, sha, index


def inventory():
    report=json.loads((OUT/'data_verified.json').read_text(encoding='utf8'))
    for name,expected in report['metadata'].items():
        require(sha((ROOT.parent/name).read_bytes())==expected,'Changed metadata')
    def read(name):
        return json.loads((ROOT.parent/name).read_text(encoding='utf-8-sig'))
    files=index(read('prepared_audio_manifest.json')['files'],'sample_id')
    rows=read('partitions_v1.json')['records']
    return [dict(files[r['sample_id']],split=r['split']) for r in rows]


def full_audio(f):
    root=(ROOT.parent/'raw').resolve()
    path=(root/f['source_audio_path'].removeprefix('data/raw/')).resolve()
    require(path.is_relative_to(root),'Bad source path')
    raw,x=prepare_audio(path,f)
    if sha(raw)!=f['prepared_sha256']:
        raw=(ROOT.parent/(f['sample_id']+'.wav')).read_bytes()
        require(sha(raw)==f['prepared_sha256'],'Unverified replacement')
        x=wavfile.read(io.BytesIO(raw))[1]
    return x
