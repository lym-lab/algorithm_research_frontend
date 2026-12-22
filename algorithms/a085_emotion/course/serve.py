"""Single-origin course frontend and local inference. No public bind, no login, no disk uploads."""
import argparse, io, json, secrets, threading, time, traceback, webbrowser
from email.parser import BytesParser
from email.policy import default
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from collections import OrderedDict
from urllib.parse import urlsplit, unquote
from urllib.request import build_opener, ProxyHandler
from pathlib import Path
import base64

HOST, PORT = '127.0.0.1', 8877
ROOT = f'http://{HOST}:{PORT}'
URL = ROOT + '/#/methods/a085_emotion'
ID = 'a085_emotion'
DEFAULTS = dict(model='R16', reference='female', prosody='none', seed=17)
def process(engine, raw, params):
    from inference import decode,torch
    if not isinstance(params,dict) or set(params)-set(DEFAULTS):
        raise ValueError('未知参数')
    opt={**DEFAULTS,**params}
    m,mode,fx,seed=(opt[k] for k in DEFAULTS)
    if type(seed) is not int or not 0<=seed<=9999 or m not in ('R16','A1','pair') or mode not in ('auto','strong','male','female') or fx not in ('none','level','pitch','energy'):
        raise ValueError('请选择有效的模型、参考、语气和随机种子。')
    if len(raw)>5242880:raise ValueError('音频不能超过 5 MB。')
    from soundfile import LibsndfileError
    try:x=decode(raw)
    except LibsndfileError as ex:raise ValueError('无法解码 WAV 文件。') from ex
    report={'method':ID,'options':opt,'device':engine.device,'runtime_sha256':engine.runtime_sha,'outputs':[]}
    payload=[]; notes=[]
    for name in (['R16','A1'] if m=='pair' else [m]):
        with torch.jit.optimized_execution(False):
            result=engine.run(x,name,'upload',mode,seed,fx)
        rr,w=result['report'],result['wav']
        if report['outputs'] and report['outputs'][0]['reference']!=rr['reference']:
            raise RuntimeError('reference mismatch')
        report['outputs'].append(rr)
        def add(k,label):
            payload.append((name+'-'+k+'.wav',name+' · '+label,base64.b64decode(w[k])))
        add('base','模型直接输出')
        changed=rr['selected']!='base' and w['base']!=w['auto']
        if changed:add('auto','内容筛选后')
        if 'expr' in w and w['expr']!=w['auto']:add('expr','语气处理后')
        notes.append(name+(' 选用了另一种读法' if changed else ' 沿用原输出')+('。'+rr['warning'] if rr['warning'] else ''))
    payload.append(('reference.wav','目标参考音色',base64.b64decode(w['reference'])))
    payload.append(('report.json','转写、权重与筛选记录',json.dumps(report,ensure_ascii=False,indent=2).encode()))
    return payload,'，'.join(notes)+'。先听输入，再比较输出开头。'
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):
        super().__init__(*a,directory=str(a[2].dist),**kw)
    def log_message(self,*a):pass
    def list_directory(self,p):return self.send_error(404)
    def ok(self):
        return self.headers.get('Host')==f'{HOST}:{PORT}' and self.headers.get('Origin',ROOT)==ROOT
    def end_headers(self):
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('X-Frame-Options','DENY')
        super().end_headers()
    def respond(self,obj,status=200,mime='application/json; charset=utf-8'):
        if not isinstance(obj,bytes):obj=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(obj)))
        self.end_headers()
        if self.command!='HEAD':self.wfile.write(obj)
    def do_HEAD(self):self.do_GET()
    def do_GET(self):
        if not self.ok():return self.send_error(403)
        s=self.server;p=urlsplit(self.path).path
        if p=='/health':return self.respond(s.health)
        if p=='/methods/a085_emotion.json':return self.respond(s.manifest)
        if p.startswith('/files/'):
            with s.guard:
                s.expire()
                item=s.store.get(p.split('/')[2])
                if item is None or p not in item[1]:return self.send_error(404)
                out=item[1][p]
            return self.respond(out,200,'audio/wav' if p.endswith('.wav') else 'application/json')
        if not Path(self.translate_path(p)).resolve().is_relative_to(s.dist):return self.send_error(403)
        if self.command=='HEAD':return super().do_HEAD()
        super().do_GET()
    def read_input(self):
        n=int(self.headers.get('Content-Length','0'))
        if not 1<=n<=5300000 or self.headers.get_content_type()!='multipart/form-data':
            raise ValueError('需要带 WAV 的 multipart 表单。')
        data=self.rfile.read(n)
        if len(data)!=n:raise ValueError('文件接收不完整。')
        msg=BytesParser(policy=default).parsebytes(('Content-Type: '+self.headers['Content-Type']+'\r\n\r\n').encode()+data)
        parts={}
        for v in msg.iter_parts():
            k=v.get_param('name',header='content-disposition')
            if k not in ('source_audio','parameters','method_id') or k in parts or v.is_multipart():
                raise ValueError('表单字段错误。')
            parts[k]=v.get_payload(decode=True)
        if not parts.get('source_audio') or parts.get('method_id')!=ID.encode() or len(parts.get('parameters',b''))>2048:
            raise ValueError('请检查选题编号、参数和 WAV。')
        return parts['source_audio'],json.loads(parts.get('parameters',b'{}'))
    def do_POST(self):
        if self.path!='/process' or not self.ok():return self.respond({'error':'请从本机课程平台运行。'},403)
        s=self.server
        if not s.lock.acquire(False):return self.respond({'error':'上一条仍在转换，请稍后再试。'},429)
        try:
            self.connection.settimeout(20)
            payload,note=process(s.engine,*self.read_input())
            key=secrets.token_hex(16);store={};art=[]
            for fn,label,body in payload:
                path='/files/'+key+'/'+fn
                store[path]=body
                art.append(dict(filename=fn,kind='audio' if fn.endswith('.wav') else 'json',label=label,url=ROOT+path))
            with s.guard:
                s.expire();s.store[key]=(time.monotonic(),store)
                while len(s.store)>8:s.store.popitem(last=False)
            self.respond(dict(message=note,artifacts=art))
        except (ConnectionError,TimeoutError):return
        except ValueError as ex:self.respond({'error':str(ex)[:150]},400)
        except Exception:
            traceback.print_exc()
            self.respond({'error':'未能处理该录音，请更换清晰的英文 WAV。'},500)
        finally:s.lock.release()

class App(ThreadingHTTPServer):
    def expire(self):
        now=time.monotonic()
        while self.store and now-next(iter(self.store.values()))[0]>=900:self.store.popitem(last=False)
    def service_actions(self):
        with self.guard:self.expire()
def main():
    global ROOT, PORT, URL
    ap=argparse.ArgumentParser()
    ap.add_argument('--dist',type=Path,default=Path('dist'))
    ap.add_argument('--weights',type=Path,default=Path('a085-runtime.zip'))
    ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--open',action='store_true')
    ap.add_argument('--client-port',type=int,choices=[8877,8878],default=8877,
                    help='Local browser port for a private SSH forward')
    ap.add_argument('--listen-port',type=int,choices=[8877,8878],default=8877)
    args=ap.parse_args()
    PORT=args.client_port
    ROOT=f'http://{HOST}:{PORT}'
    URL=ROOT+'/#/methods/a085_emotion'
    if args.open:
        try:
            info=json.load(build_opener(ProxyHandler({})).open(ROOT+'/health',timeout=1))
            if info.get('service')=='a085-course-v1':
                webbrowser.open(URL);return
        except (OSError,ValueError):pass
    from inference import Engine,torch,steps
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if not (args.dist/'index.html').is_file():raise SystemExit('请先构建课程平台。')
    cfg=json.loads((args.dist/'methods/a085_emotion.json').read_bytes())
    if cfg['adapter']['endpoint']!='http://127.0.0.1:8877/process':raise SystemExit('课程平台接口配置与本版本不匹配。')
    cfg['adapter']['endpoint']=ROOT+'/process'
    with App((HOST,args.listen_port),Handler) as s:
        s.manifest=cfg
        s.dist=args.dist.resolve()
        s.guard=threading.Lock();s.lock=threading.Lock();s.store=OrderedDict()
        print('Loading A085',device,flush=True)
        with torch.jit.optimized_execution(False):s.engine=Engine(args.weights,device)
        s.health=dict(service='a085-course-v1',models=steps,device=device,runtime_sha256=s.engine.runtime_sha,
                      client_port=PORT,listen_port=args.listen_port,session=secrets.token_hex(6))
        print('READY',URL,flush=True)
        if args.open:webbrowser.open(URL)
        try:s.serve_forever()
        except KeyboardInterrupt:pass
if __name__=='__main__':main()
