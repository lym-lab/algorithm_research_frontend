"""Run end-to-end checks against the actual service on loopback (or its SSH tunnel)."""
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError
import hashlib,io,json,secrets,time,wave
from pathlib import Path
import argparse
BASE='http://127.0.0.1:8877'
if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--port',type=int,choices=[8877,8878],default=8877)
    port=args.parse_args().port
    BASE=f'http://127.0.0.1:{port}'
op=build_opener(ProxyHandler({}))
def get(path):
    url=path if path.startswith('http') else BASE+'/'+path
    assert url.startswith(BASE+'/')
    with op.open(url,timeout=30) as f:return f.read()
def run(audio,params,origin=BASE):
    sep=secrets.token_hex(18)
    data=[]
    for n,v in [('source_audio',audio),('method_id',b'a085_emotion'),('parameters',json.dumps(params).encode())]:
        suffix='; filename="input.wav"\r\nContent-Type: audio/wav' if n=='source_audio' else ''
        data.extend([f'--{sep}\r\nContent-Disposition: form-data; name="{n}"{suffix}\r\n\r\n'.encode(),v,b'\r\n'])
    data.append(f'--{sep}--\r\n'.encode())
    req=Request(BASE+'/process',data=b''.join(data),headers={'Content-Type':'multipart/form-data; boundary='+sep,'Origin':origin})
    return json.load(op.open(req,timeout=120))
if __name__=='__main__':
    health=json.loads(get('health'))
    print(health,flush=True)
    assert health['service']=='a085-course-v1'
    assert b'assets/' in get('')
    assert 'a085_emotion.json' in json.loads(get('methods/index.json'))
    cfg=json.loads(get('methods/a085_emotion.json'))
    assert cfg['adapter']['endpoint']==BASE+'/process'
    rows=[]
    for i,g in enumerate(cfg['examples']):
        assert get(g['output']['src'])[:4]==b'RIFF'
        wav=get(g['input']['src'])
        start=time.monotonic()
        r=run(wav,g['parameters'])
        files={a['filename']:get(a['url']) for a in r['artifacts']}
        report=json.loads(files.pop('report.json'))
        assert report['options']==g['parameters']
        for name,data in files.items():
            with wave.open(io.BytesIO(data)) as w:
                assert w.getframerate()==16000 and w.getnframes()>11000 and w.getnchannels()==1
        key=g['parameters']['model']
        assert key+'-base.wav' in files and 'reference.wav' in files
        if i==0:assert key+'-auto.wav' in files and files[key+'-auto.wav']!=files[key+'-base.wav']
        if i==2:assert key+'-expr.wav' in files
        rec=dict(input=g['input']['src'],elapsed=round(time.monotonic()-start,2),downloads=list(files),report=report)
        print(i,rec['elapsed'],rec['downloads'],flush=True);rows.append(rec)
    for inp,params,origin,status in [(b'broken',{},BASE,400),(wav,{'seed':-1},BASE,400),(wav,{},'https://invalid.example',403)]:
        try:run(inp,params,origin)
        except HTTPError as exc:assert exc.code==status
        else:raise AssertionError('rejected input was accepted')
    pair=run(wav,{'model':'pair','reference':'auto','seed':11})
    reports=json.loads(get(pair['artifacts'][-1]['url']))['outputs']
    assert len(reports)==2 and reports[0]['reference']==reports[1]['reference']
    print('PASS pair, same reference, invalid file/parameter/origin rejected',flush=True)
    Path('verified-course.json' if port==8877 else 'verified-course-8878.json').write_text(json.dumps(dict(health=health,examples=rows,pair=reports,negative=[400,400,403]),indent=2),encoding='utf8')
