"""End-to-end self-test on synthetic data. No downloaded weights or music required."""
import json,time,sys,threading,tempfile,uuid
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from service import ID,CUSTOM,LocalServer,API,SAMPLE,compute,pixels

def send(url,method,params,files):
    sep=uuid.uuid4().hex
    parts=[]
    for name,value in dict(method_id=method.encode(),parameters=json.dumps(params).encode(),**files).items():
        filename='; filename="test.bin"' if name in files else ''
        parts.append((f'--{sep}\r\nContent-Disposition: form-data; name="{name}"{filename}\r\n\r\n').encode()+value+b'\r\n')
    req=Request(url+'/process',b''.join(parts)+f'--{sep}--\r\n'.encode(),{'Content-Type':'multipart/form-data; boundary='+sep})
    with urlopen(req,timeout=380) as r:response=json.load(r)
    out={}
    for item in response['artifacts']:
        with urlopen(url+item['url']) as f:out[item['filename']]=f.read()
    return out,json.loads(out['metrics.json'])

def main():
    key='course-demo-2026'
    with LocalServer(('127.0.0.1',0),API) as server:
        threading.Thread(target=server.serve_forever,daemon=True).start()
        url='http://127.0.0.1:'+str(server.server_port)
        audio=(SAMPLE/'host.wav').read_bytes()
        for codec in ('hybrid128','single64','paper64','paper128'):
            start=time.monotonic()
            side=128 if codec.endswith('128') else 64
            params=dict(key=key,codec=codec,action='crop' if codec=='hybrid128' else 'roundtrip')
            data,metrics=send(url,ID,params,dict(audio=audio))
            print(codec,round(time.monotonic()-start,2),metrics,flush=True)
            ref=pixels((SAMPLE/f'mark{side}.png').read_bytes(),side)
            assert metrics['errors']==int((pixels(data['restored.png'],side)!=ref).sum())
            if codec in ('hybrid128','single64'):
                assert metrics['errors']==0 and metrics['ncc']==1
                if '--samples' in sys.argv:
                    (SAMPLE/f'marked{side}.wav').write_bytes(data['marked.wav'])
                    (SAMPLE/f'restored{side}.png').write_bytes(data['restored.png'])
                    if codec=='hybrid128':(SAMPLE/'crop.wav').write_bytes(data['crop.wav'])
            if codec=='hybrid128':
                params['action']='extract'
                d,m=send(url,ID,params,dict(audio=data['marked.wav']))
                assert 'errors' not in m and (pixels(d['restored.png'],side)==ref).all()
                print('blind',m,flush=True)
        params=dict(key='unit-test-2026',codec='hybrid128',action='roundtrip')
        d,m=send(url,CUSTOM,params,dict(audio=audio,logo=(SAMPLE/'mark128.png').read_bytes()))
        assert m['errors']==0
        print('custom',m,flush=True)
        for files in [dict(audio=b'bad'),dict(audio=audio,logo=(SAMPLE/'mark64.png').read_bytes()),dict(audio=audio)]:
            try:send(url,CUSTOM,params,files)
            except HTTPError as ex:
                assert ex.code==400 and 'error' in json.load(ex)
            else:raise AssertionError('bad input accepted')
        server.shutdown()
        print('PASS')
if __name__=='__main__':main()
