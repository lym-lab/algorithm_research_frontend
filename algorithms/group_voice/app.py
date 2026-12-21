import os,tempfile,base64,webbrowser,threading,traceback,json,uuid,cgi
from urllib.parse import urlsplit,parse_qs,unquote
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
import numpy as np
from speech import *
from protect import defend,vec

class Service(BaseHTTPRequestHandler):
    def send(self,data,mime='application/json',code=200):
        if isinstance(data,dict): data=json.dumps(data).encode()
        self.send_response(code)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('Access-Control-Allow-Origin','*')
        self.send_header('Access-Control-Allow-Methods','GET,POST,OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Content-Type, X-Text')
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin','*')
        self.send_header('Access-Control-Allow-Methods','GET,POST,OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Content-Type, X-Text')
        self.send_header('Access-Control-Max-Age','86400')
        self.end_headers()

    def do_GET(self):
        path=urlsplit(self.path).path
        if path in ('/','/index.html'):
            self.send((ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        elif path=='/data.js':
            self.send((ROOT/'data.js').read_bytes(),'text/javascript; charset=utf-8')
        elif path.startswith('/files/'):
            name=path[len('/files/'):]
            if not name or '/' in name or '..' in name:
                self.send_error(404); return
            fp=ROOT/'generated'/name
            if fp.exists():
                self.send(fp.read_bytes(),'audio/wav')
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def _process(self, raw, mode='protect', engine='cpu', text=''):
        if mode not in ['voice','protect','content']:
            raise ValueError('unknown mode')
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'in.wav'; o=p.with_name('out.wav')
            p.write_bytes(raw); x=load(p)
            if not 8000<=len(x)<=16000*(30 if mode=='protect' else 180) or not np.all(np.isfinite(x)) or np.max(abs(x))<0.001:
                raise ValueError('请使用有声 WAV，最短 0.5 秒，防克隆最长 30 秒，其余 180 秒')
            save(p,x); a=''; msg=''
            if engine=='original':
                from adapters import research
                msg=research(mode,p,o)
            elif mode=='protect':
                save(o,defend(x)); msg='单编码器优化，12 步。'
            else:
                a=text.strip() or transcribe(x)
                if not a: raise ValueError('未识别出英文，可手填文字')
                b=rewrite(a) if mode=='content' else a
                if not b: raise ValueError('处理后没有可读内容')
                save(o,anonymous(b)); msg='合成文本　'+b
            y=load(o)
            if max(len(x),len(y))<=480000:
                msg+='\n声纹余弦相似度 %.4f'%float(vec(x)@vec(y))
            return o.read_bytes(), msg, a

    def do_POST(self):
        try:
            q=urlsplit(self.path); args=parse_qs(q.query)
            if q.path!='/process': raise ValueError('not found')
            n=int(self.headers.get('Content-Length','0'))
            ctype=self.headers.get('Content-Type','')
            if ctype.startswith('multipart/form-data'):
                if not 0<n<=30000000: raise ValueError('请求过大')
                form=cgi.FieldStorage(
                    fp=self.rfile,
                    headers=self.headers,
                    environ={'REQUEST_METHOD':'POST',
                             'CONTENT_TYPE':ctype,
                             'CONTENT_LENGTH':str(n)}
                )
                if 'input_audio' not in form:
                    raise ValueError('缺少 input_audio')
                raw=form['input_audio'].file.read()
                if not 0<len(raw)<=20000000:
                    raise ValueError('请使用 20 MB 以内的 WAV')
                params_raw=form.getvalue('parameters') or '{}'
                if isinstance(params_raw,list):
                    params_raw=params_raw[0]
                params=json.loads(params_raw) if isinstance(params_raw,str) else {}
                mode=params.get('mode','protect')
                engine=params.get('engine','cpu')
                text=params.get('text','') or unquote(self.headers.get('X-Text',''))
                out_bytes,msg,asr=self._process(raw,mode,engine,text)
                out_dir=ROOT/'generated'
                out_dir.mkdir(exist_ok=True)
                fname=f"{uuid.uuid4().hex}.wav"
                (out_dir/fname).write_bytes(out_bytes)
                host=self.headers.get('Host') or '120.46.158.251:8765'
                url=f"http://{host}/files/{fname}"
                self.send({
                    'message':msg,
                    'artifacts':[
                        {'kind':'audio','label':'处理结果','filename':'out.wav','url':url}
                    ],
                    'asr':asr
                })
                return
            if not 0<n<=25000000: raise ValueError('请使用 25 MB 以内的 WAV')
            mode=args.get('mode',['protect'])[0]
            original=args.get('engine',['cpu'])[0]=='original'
            if mode not in ['voice','protect','content']:
                raise ValueError('unknown mode')
            raw=self.rfile.read(n)
            out_bytes,msg,asr=self._process(raw,mode,'original' if original else 'cpu',unquote(self.headers.get('X-Text','')))
            self.send(dict(audio=base64.b64encode(out_bytes).decode(),message=msg,asr=asr))
        except Exception as err:
            traceback.print_exc()
            self.send(dict(error=str(err)[:240]),code=400)

if __name__=='__main__':
    server=HTTPServer(('0.0.0.0',8765),Service)
    print('http://127.0.0.1:8765',flush=True)
    if not os.getenv('NO_BROWSER'):
        webbrowser.open('http://127.0.0.1:8765')
    server.serve_forever()
