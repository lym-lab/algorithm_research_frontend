import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

def main():
    from n019_service.app import create_app
    from n019_service.config import ServiceConfig
    root = Path(__file__).resolve().parents[2]
    samples = root / 'public/samples/n019'
    manifest = json.loads((root/'public/methods/n019.json').read_text(encoding='utf8'))
    audit = json.loads((samples/'provenance.json').read_text())
    origin = 'https://frontend.invalid'
    headers = {'Origin': origin}
    with TemporaryDirectory() as tmp:
        os.environ.update(N019_PUBLIC_BASE_URL='https://api.invalid', N019_RESULTS_DIR=tmp)
        with TestClient(create_app(config=ServiceConfig.from_env()),base_url='https://api.invalid') as client:
            assert client.get('/health').json()['model']['assets_sha256'] == audit['model']
            for e in manifest['examples']:
                raw = (root/'public'/e['input']['src']).read_bytes()
                seed = e['parameters']['seed']
                expected = next(i for i in audit['outputs'] if i['seed']==seed)
                r = client.post('/process',headers=headers,files={'input_file':('input.wav',raw,'audio/wav')},
                                data={'method_id':manifest['id'],'parameters':json.dumps(e['parameters'])})
                assert r.status_code == 200, r.text
                assert r.headers['access-control-allow-origin'] in ('*',origin)
                items = r.json()['artifacts']
                assert [i['kind'] for i in items] == ['audio','json']
                files = []
                for item in items:
                    url = urlsplit(item['url'])
                    assert (url.scheme,url.netloc)==('https','api.invalid')
                    resp = client.get(url.path,headers=headers)
                    assert resp.status_code==200 and resp.headers['access-control-allow-origin'] in ('*',origin)
                    files.append(resp)
                report = files[1].json()
                assert report['seed']==seed and report['target_speaker']==expected['target_speaker']
                assert report['input']['sha256']==audit['input']
                digest = hashlib.sha256(files[0].content).hexdigest()
                assert digest==report['output']['sha256']
                print(seed, digest, 'matches packaged WAV:',digest==expected['sha256'])
                assert client.get(url.path.replace('report.json','input.wav')).status_code==404

if __name__=='__main__':
    main()
