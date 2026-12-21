"""Loopback adapter for the course Vite frontend, Python 3.10."""
import json, os, sys, secrets, time
from pathlib import Path
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer
from collections import OrderedDict
sys.path.insert(0,str(Path(__file__).resolve().parent/'local_app'))
from engine import Engine
engine=Engine()
cache=OrderedDict()
allowed_origins={s.strip() for s in os.environ.get(
    'KEYBOUND_ALLOWED_ORIGINS',
    'http://localhost:5173,http://127.0.0.1:5173'
).split(',') if s.strip()}
class Handler(BaseHTTPRequestHandler):
    def reply(self,status,value,mime='application/json'):
        if not isinstance(value,bytes):
            value=json.dumps(value,ensure_ascii=False).encode()
        self.send_response(status)
        origin=self.headers.get('Origin','')
        if origin in allowed_origins:
            self.send_header('Access-Control-Allow-Origin',origin)
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.send_header('Access-Control-Allow-Methods','POST, GET, OPTIONS')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(value)))
        self.end_headers()
        self.wfile.write(value)
    def do_OPTIONS(self):
        self.reply(204,b'')
    def do_GET(self):
        rec=cache.get(self.path)
        if rec and rec[0]>time.monotonic():
            return self.reply(200,rec[1],rec[2])
        self.reply(404,{'error':'结果不存在或已过期'})
    def do_POST(self):
        if self.path!='/process':return self.reply(404,{'error':'未知路径'})
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<4500000:raise ValueError('请求超过限制')
            raw=('Content-Type: '+self.headers['Content-Type']+'\r\n\r\n').encode()+self.rfile.read(size)
            m=BytesParser(policy=default).parsebytes(raw)
            fields={p.get_param('name',header='content-disposition'):p.get_payload(decode=True) for p in m.iter_parts()}
            if fields['method_id']!=b'a039_keybound':raise ValueError('方法 ID 不符')
            args=json.loads(fields['parameters'])
            if args['mode'] not in ['embed','verify']:raise ValueError('操作无效')
            audio=fields['input_file']
            msg,key=args['message'],args['secret']
            if not isinstance(msg,str) or not isinstance(key,str):raise ValueError('消息和密钥需为字符串')
            items=[]
            def add(kind,label,filename,mime,data):
                url='/results/'+secrets.token_hex(16)+'/'+filename
                cache[url]=(time.monotonic()+600,data,mime)
                while len(cache)>32:cache.popitem(last=False)
                items.append(dict(kind=kind,label=label,filename=filename,url=url))
            if args['mode']=='embed':
                audio=engine.embed(audio,msg,key)
                add('audio','水印语音','marked.wav','audio/wav',audio)
            out=engine.verify(audio,msg,key)
            add('json','验证报告','verification.json','application/json',json.dumps(out,indent=2).encode())
            self.reply(200,dict(message='来源验证通过' if out['source_verified'] else '来源未通过',artifacts=items))
        except (ValueError,TypeError,KeyError,RuntimeError) as exc:
            self.reply(400,{'error':'请检查 WAV、操作及两串 16 位参数。'+str(exc)[:90]})
if __name__=='__main__':
    HTTPServer((os.environ.get('KEYBOUND_HOST','127.0.0.1'),
                int(os.environ.get('KEYBOUND_PORT','18765'))),Handler).serve_forever()
