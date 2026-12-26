from pathlib import Path
import sys,json,time,threading,urllib.request,urllib.error,io,hashlib,platform
import numpy as np,soundfile as sf,torch
import argparse
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);args=p.parse_args()
code=Path(__file__).resolve().parent;repo=code.parents[1];root=args.output_dir.resolve();root.mkdir(exist_ok=True,parents=True);sys.path.insert(0,str(code))
import server
from inference import Engine
start=time.monotonic();server.ENGINE=Engine(args.assets,'cpu');print('ENGINE_READY',time.monotonic()-start,flush=True)
srv=server.ThreadingHTTPServer(('127.0.0.1',8765),server.Handler);srv.output=root/'private_results';srv.output.mkdir(exist_ok=True);srv.device='cpu';srv.public_url='http://127.0.0.1:8765';srv.origins={'http://127.0.0.1:5173'}
threading.Thread(target=srv.serve_forever,daemon=True).start()
samples=root/'samples';samples.mkdir(exist_ok=True);payload=(repo/'public/samples/group_a088_easy/input.wav').read_bytes()
def call(audio,parameters,method='group_a088_easy'):
 boundary='A088IntegrationBoundary';body=b''
 for name,value in [('method_id',method.encode()),('parameters',json.dumps(parameters).encode()),('audio',audio)]:
  body+=('--'+boundary+'\r\nContent-Disposition: form-data; name="'+name+'"'+('; filename="input.wav"' if name=='audio' else '')+'\r\n\r\n').encode()+value+b'\r\n'
 body+=('--'+boundary+'--\r\n').encode()
 req=urllib.request.Request(srv.public_url+'/process',data=body,headers={'Content-Type':'multipart/form-data; boundary='+boundary,'Origin':'http://127.0.0.1:5173'})
 try:
  with urllib.request.urlopen(req,timeout=600) as r:
   assert r.headers.get('Access-Control-Allow-Origin')=='http://127.0.0.1:5173';return r.status,json.load(r)
 except urllib.error.HTTPError as e:return e.code,json.load(e)
results={};checks=[]
try:
 for mode in ['d2000','two']:
  s,r=call(payload,{'variant':mode,'seed':2025});assert s==200,r
  assert len(r['artifacts'])==2
  for art in r['artifacts']:
   with urllib.request.urlopen(art['url']) as response:raw=response.read()
   if art['kind']=='audio':
    a,sr=sf.read(io.BytesIO(raw));assert sr==16000 and len(a)>0 and np.isfinite(a).all()
    (samples/('output-'+mode+'.wav')).write_bytes(raw)
   else:results[mode]=json.loads(raw)
  print('MODEL_HTTP_PASS',mode,results[mode]['processing_seconds'],flush=True)
 status,r=call(payload,{'variant':'two','seed':True});assert status==422;checks.append('reject_boolean_seed')
 status,r=call(payload,{'variant':'unknown'});assert status==422;checks.append('reject_unknown_variant')
 status,r=call(payload,{},'other');assert status==422;checks.append('reject_method_id')
 status,r=call(b'not a wave',{});assert status==422;checks.append('reject_invalid_audio')
 # A different user input must be processed, not replaced by an existing sample.
 a,sr=sf.read(io.BytesIO(payload),dtype='float32');a=a[:sr]*.8
 buf=io.BytesIO();sf.write(buf,a,sr,format='WAV',subtype='PCM_16')
 s,r=call(buf.getvalue(),{'variant':'d2000','seed':2026});assert s==200
 with urllib.request.urlopen(r['artifacts'][0]['url']) as res:a2,sr2=sf.read(io.BytesIO(res.read()))
 assert len(a2)==sr and sr2==16000;checks.append('fresh_one_second_input_actual_inference')
 results['environment']={'python':platform.python_version(),'torch':torch.__version__,'platform':platform.platform(),'device':'cpu','threads':torch.get_num_threads()}
 results['checks']=checks;results['total_seconds']=time.monotonic()-start
 (samples/'sample-results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
 print('ALL_HTTP_CHECKS_PASSED',checks,flush=True)
finally:srv.shutdown();srv.server_close()
