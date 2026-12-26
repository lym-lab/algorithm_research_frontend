"""Local synchronous HTTP adapter. Model assets and user results remain external to git."""
import argparse,hashlib,io,json,os,re,threading,time,uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from email.parser import BytesParser
from email.policy import default
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BUSY=threading.Lock();ENGINE=None
def decode(raw):
    try:a,sr=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True)
    except Exception:raise ValueError('无法解码音频，请上传有效 WAV 文件')
    if sr<8000 or sr>96000 or a.shape[1]>2 or not .1<=len(a)/sr<=30:raise ValueError('要求0.1–30秒、单声道或双声道、8–96kHz音频')
    a=a.mean(1)
    if not np.isfinite(a).all() or np.max(np.abs(a))<1e-7:raise ValueError('音频包含无效采样或为静音')
    if sr!=16000:
        from math import gcd
        g=gcd(sr,16000);a=resample_poly(a,16000//g,sr//g).astype('float32')
    return a
def params(value):
    if not isinstance(value,dict) or set(value)-{'variant','seed'}:raise ValueError('参数只能包含variant和seed')
    mode=value.get('variant','two');seed=value.get('seed',2025)
    if mode not in ('d2000','two'):raise ValueError('variant必须为d2000或two')
    if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<=2147483647:raise ValueError('seed必须是0–2147483647的整数')
    return mode,seed
class Handler(BaseHTTPRequestHandler):
    def headers_common(self):
        origin=self.headers.get('Origin','')
        if origin in self.server.origins:self.send_header('Access-Control-Allow-Origin',origin);self.send_header('Vary','Origin')
        self.send_header('Access-Control-Allow-Methods','GET,POST,OPTIONS');self.send_header('Access-Control-Allow-Headers','Content-Type')
    def send_json(self,status,obj):
        raw=json.dumps(obj,ensure_ascii=False).encode();self.send_response(status);self.headers_common();self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_OPTIONS(self):self.send_response(204);self.headers_common();self.end_headers()
    def do_GET(self):
        if self.path=='/health':return self.send_json(200,{'status':'ready' if ENGINE else 'not-ready','method_id':'group_a088_easy','device':self.server.device})
        match=re.fullmatch(r'/files/([0-9a-f]{32})/(anonymous\.wav|parameters\.json)',self.path)
        if not match:return self.send_json(404,{'error':'文件不存在'})
        p=self.server.output/match[1]/match[2]
        if not p.is_file() or time.time()-p.stat().st_mtime>3600:return self.send_json(404,{'error':'结果不存在或已过期'})
        raw=p.read_bytes();self.send_response(200);self.headers_common();self.send_header('Content-Type','audio/wav' if p.suffix=='.wav' else 'application/json');self.send_header('Content-Disposition','inline; filename="'+p.name+'"');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
    def do_POST(self):
        if self.path!='/process':return self.send_json(404,{'error':'接口不存在'})
        if not BUSY.acquire(blocking=False):return self.send_json(429,{'error':'正在处理其他任务，请稍后重试'})
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=9*1024**2:return self.send_json(413,{'error':'请求大小必须在9MB以内'})
            ct=self.headers.get('Content-Type','')
            if not ct.lower().startswith('multipart/form-data;'):raise ValueError('要求multipart/form-data请求')
            msg=BytesParser(policy=default).parsebytes(('Content-Type: '+ct+'\r\nMIME-Version: 1.0\r\n\r\n').encode()+self.rfile.read(length))
            fields={}
            if not msg.is_multipart():raise ValueError('multipart边界无效')
            for part in msg.iter_parts():
                name=part.get_param('name',header='content-disposition')
                if name not in ('audio','parameters','method_id') or name in fields:raise ValueError('请求字段缺失、重复或不受支持')
                fields[name]=part.get_payload(decode=True)
            if fields.get('method_id',b'').decode()!='group_a088_easy':raise ValueError('method_id不匹配')
            if 'audio' not in fields or len(fields['audio'])>8*1024**2:raise ValueError('请提供8MB以内的audio文件')
            mode,seed=params(json.loads(fields.get('parameters',b'{}')));a=decode(fields['audio'])
            start=time.monotonic();y,key=ENGINE.run(a,mode,seed)
            # Only group-owned UUID directories are eligible for TTL cleanup.
            for folder in self.server.output.iterdir():
                if re.fullmatch('[0-9a-f]{32}',folder.name) and folder.is_dir() and time.time()-folder.stat().st_mtime>3600:
                    import shutil
                    shutil.rmtree(folder)
            task=uuid.uuid4().hex;folder=self.server.output/task;folder.mkdir()
            sf.write(folder/'anonymous.wav',y,16000,subtype='PCM_16')
            report={'method_id':'group_a088_easy','variant':mode,'seed':seed,'sampling_key':key,'sampling_rule':'SHA256 of decoded mono 16k float32 samples','input_sha256':hashlib.sha256(fields['audio']).hexdigest(),'seconds':len(a)/16000,'processing_seconds':time.monotonic()-start,'source_identity_labels_used':False,'expires_in_seconds':3600,'metrics':'未对用户上传音频计算WER/UAR/EER'}
            (folder/'parameters.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
            base=self.server.public_url+'/files/'+task+'/'
            self.send_json(200,{'message':'实际推理完成','artifacts':[{'kind':'audio','label':'匿名语音','filename':'anonymous.wav','url':base+'anonymous.wav'},{'kind':'json','label':'处理参数与运行记录','filename':'parameters.json','url':base+'parameters.json'}]})
        except (ValueError,UnicodeDecodeError) as e:self.send_json(422,{'error':str(e)[:250]})
        except Exception:
            import traceback
            traceback.print_exc()
            self.send_json(500,{'error':'模型处理失败，请查看服务端日志；确认模型文件和运行资源可用'})
        finally:BUSY.release()
def main():
    global ENGINE
    p=argparse.ArgumentParser();p.add_argument('--assets',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8765);p.add_argument('--public-url',default='http://127.0.0.1:8765');p.add_argument('--cors-origins',default='http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:5174,http://localhost:5174,http://127.0.0.1:4173,http://localhost:4173');args=p.parse_args()
    from inference import Engine
    ENGINE=Engine(args.assets,args.device)
    output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=True)
    srv=ThreadingHTTPServer((args.host,args.port),Handler);srv.output=output;srv.device=args.device;srv.public_url=args.public_url.rstrip('/');srv.origins=set(args.cors_origins.split(','));srv.serve_forever()
if __name__=='__main__':main()
