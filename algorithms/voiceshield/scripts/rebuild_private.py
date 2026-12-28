"""Generate private examples only from locally authorized, aligned source WAVs."""
from lab import ROOT,app,samples
from io import BytesIO
from pathlib import Path
import hashlib,json,sys

def generate(public):
    choices=samples();assert {'single','long'}<=choices.keys()
    cfg=json.loads((public/'methods/local_safespeech.json').read_bytes());assets={}
    with app.test_client() as client:
        for key,ex in zip(('single','long'),cfg['examples'],strict=True):
            src=choices[key]['path'].read_bytes();params=ex['parameters'];assert params=={'steps':'1'}
            r=client.post('/course/process',data={'method_id':cfg['id'],'parameters':json.dumps(params),'audio':(BytesIO(src),'input.wav')});assert r.status_code==200,r.json
            files={a['kind']:client.get(a['url']).data for a in r.json['artifacts']};rep=json.loads(files['json']);assert rep['steps']==1
            for side,data in [('input',src),('output',files['audio'])]:
                assert hashlib.sha256(data).hexdigest()==rep['reproduction'][side+'_sha256']
                dst=(public/ex[side]['src']).resolve();assert dst.parent==(public/'samples/local_safespeech').resolve() and dst.suffix=='.wav' and not dst.exists()
                assets[dst]=data
    assert len(assets)==4
    for dst,data in assets.items():
        dst.parent.mkdir(exist_ok=True,parents=True)
        with dst.open('xb') as f:f.write(data)
    print('4 local-only files verified; do not publish without clearance')
if __name__=='__main__':
    if sys.argv[1:]!=['--local-only'] or not __debug__:raise SystemExit('Review rights before using --local-only; never use -O')
    generate(ROOT.parents[1]/'public')
