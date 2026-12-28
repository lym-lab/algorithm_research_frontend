"""Offline rejection paths; no model execution or output fixtures."""
import json
from io import BytesIO
from lab import app, samples

URL='/course/process'
ORIGIN='http://127.0.0.1:4173'
SAFE='local_safespeech'
MARK='local_silentcipher'
DIAG='local_mimic_blocker'


def main():
    count=0
    with app.test_client() as c:
        def reject(method, params, code=400, raw=b'not a WAV', duplicate=False):
            nonlocal count
            file=(BytesIO(raw),'upload.wav')
            data={'method_id':method,'parameters':json.dumps(params),
                  'audio':[file,(BytesIO(raw),'other.wav')] if duplicate else file}
            r=c.post(URL,data=data,headers={'Origin':ORIGIN})
            assert r.status_code==code and r.is_json and r.json.get('error'), (code,r.status_code,r.json)
            assert r.headers['Access-Control-Allow-Origin']==ORIGIN and 'artifacts' not in r.json
            count+=1
        reject('unknown',{})
        reject(MARK,{'action':'decode'},duplicate=True)
        reject(MARK,{'action':'decode'})
        reject(MARK,{'action':'encode','message':'1 2 3 4 256'})
        reject(MARK,{'action':'encode','message':' '*15+'1 2 3 4 5'})
        reject(DIAG,{'variant':'other'})
        reject(DIAG,{'variant':'hubert'})
        reject(DIAG,{'variant':'wavlm'},413,b'x'*(7*1024**2+1))
        reject(MARK,{'action':'decode'},413,b'x'*(8*1024**2+1))
        for value in (True,2,'01',1.0,None,[]): reject(SAFE,{'steps':value})
        reject(SAFE,[],400)
        reject(SAFE,{'steps':1},413,b'x'*(1024**2+1))
        choices=samples()
        long=choices['long']['path'].read_bytes()
        for steps in ('10',10): reject(SAFE,{'steps':steps},400,long)
        reject(SAFE,{'steps':'1'},422,long[:-1]+bytes([long[-1]^1]))
        r=c.post(URL,json={}); assert r.status_code==415 and r.json['error']
        r=c.options(URL,headers={'Origin':ORIGIN}); assert 'POST' in r.headers['Access-Control-Allow-Methods']
        r=c.get('/course/files/missing/report.json',headers={'Origin':ORIGIN})
        assert r.status_code==404 and r.json['error'] and r.headers['Cache-Control']=='no-store'
        print(count,'multipart rejections; JSON body, preflight and expired link checks passed')


if __name__=='__main__': main()
