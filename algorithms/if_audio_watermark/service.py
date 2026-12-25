"""Course frontend adapter. Local CPU service; uploaded filenames are never used as paths."""
import io,json,math,os,secrets,sys,tempfile,subprocess,time,wave,threading
from pathlib import Path
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from PIL import Image
from scipy.io import wavfile

HERE=Path(__file__).resolve().parent
SAMPLE=HERE.parents[1]/'public'/'samples'/'if_audio_watermark'
ID='if_audio_watermark'
CUSTOM='if_audio_custom'
cache={}
mutex=threading.Lock()
slot=threading.BoundedSemaphore(1)
TTL=900

def require(test,hint):
    if not test:raise ValueError(hint)

def audio(data):
    require(len(data)<=4*1024**2,'WAV 超出 4 MB。')
    with wave.open(io.BytesIO(data)) as w:
        require(w.getparams()[:3]==(1,2,44100) and w.getcomptype()=='NONE','请使用 44.1 kHz、单声道、16 位 PCM WAV。')
        n=w.getnframes()
        require(573300<=n<=1014300,'请核对音频时长，嵌入需要 20 秒。')
        raw=w.readframes(n)
        require(len(raw)==n*2,'WAV 数据不完整。')
    return np.frombuffer(raw,dtype='<i2').astype(float)

def pixels(raw,side):
    require(len(raw)<=1024**2,'水印图像超出 1 MB。')
    with Image.open(io.BytesIO(raw)) as im:
        require(im.format=='PNG' and im.size==(side,side),f'请使用 {side}×{side} 像素的 PNG。')
        a=np.asarray(im.convert('RGBA'))
        require(np.all(a[:,:,3]==255) and np.all(a[:,:,:3]==a[:,:,0:1]) and np.isin(a[:,:,0],[0,255]).all(),'图片必须只包含不透明纯黑和纯白像素。')
        return (a[:,:,0]>0).astype(float)

def worker(task,method,key,raw,logo=None):
    with tempfile.TemporaryDirectory() as d:
        w=Path(d)
        (w/'input.wav').write_bytes(raw)
        if task=='embed':(w/'watermark.png').write_bytes(logo)
        p=subprocess.run([sys.executable,'-B',str(HERE/'codec.py'),task,method],cwd=w,
                         input=json.dumps(key).encode(),capture_output=True,timeout=180)
        if p.returncode==2:
            raise ValueError('当前音频未能满足失真或同步要求，请核对参数、密钥和素材。')
        if p.returncode:
            print(p.stderr.decode('utf8','replace')[-1000:],file=sys.stderr)
            raise RuntimeError('算法进程失败，请检查 Python 环境。')
        return (w/('marked.wav' if task=='embed' else 'restored.png')).read_bytes(),p.stdout.decode().strip()

def compute(method_id,params,files):
    require(method_id in (ID,CUSTOM) and isinstance(params,dict),'方法或参数无效。')
    require(set(params)=={'action','codec','key'},'请提供 action、codec、key。')
    task,method,key=(params[k] for k in ('action','codec','key'))
    require(isinstance(key,str) and 1<=len(key.strip()) and len(key)<=256,'须提供 1 至 256 个字符的实验密钥。')
    require(method in ('hybrid128','single64','paper64','paper128'),'算法版本无效。')
    require(task in ('roundtrip','extract','crop') and (task!='crop' or method=='hybrid128'),'裁剪测试仅支持双层版。')
    require('audio' in files and set(files)<=({'audio','logo'} if method_id==CUSTOM else {'audio'}),'请核对文件字段。')
    raw=files['audio']
    x=audio(raw)
    if task!='extract' or method!='hybrid128':
        require(len(x)==882000,'嵌入和非双层模式提取需要正好 20 秒（882000 点）。')
    side=128 if method.endswith('128') else 64
    metrics={'codec':method,'action':task,'sample_rate':44100,'input_samples':len(x),'bits':side**2}
    results=[]
    source=raw
    ref=files.get('logo')
    if task!='extract':
        require(np.std(x)>0.5,'不能在静音或常量片段上进行该实验。')
        if ref is None:
            require(method_id==ID,'请选择与算法尺寸一致的二值水印。')
            ref=(SAMPLE/f'mark{side}.png').read_bytes()
        pixels(ref,side)
        marked,_=worker('embed',method,key,raw,ref)
        y=audio(marked)
        noise=np.sum((x-y)**2)
        metrics['snr_db']=round(float(10*np.log10((x@x)/noise)),6) if noise else None
        results.extend([('输入水印','watermark.png',ref),('含水印音频','marked.wav',marked)])
        source=marked
        if task=='crop':
            stream=io.BytesIO()
            wavfile.write(stream,44100,y[264600:].astype('<i2'))
            source=stream.getvalue()
            results.append(('开头裁去 6 秒','crop.wav',source))
    restored,mode=worker('extract',method,key,source)
    metrics['reader']=mode
    results.append(('独立进程恢复图','restored.png',restored))
    msg=['已完成盲提取']
    if 'snr_db' in metrics:msg.append(f"嵌入 SNR {metrics['snr_db']} dB")
    if ref is not None:
        orig,got=pixels(ref,side),pixels(restored,side)
        count=int((orig!=got).sum())
        denom=np.linalg.norm(orig)*np.linalg.norm(got)
        metrics.update(errors=count,ber=count/orig.size,ncc=round(float((orig*got).sum()/denom),9) if denom else None)
        msg.append(f"误码 {count}/{orig.size}，BER {metrics['ber']:.4%}，NCC "+(str(metrics['ncc']) if denom else '未定义'))
    else:msg.append('未提供参考图，仅输出恢复图和提取方式')
    results.append(('运行指标','metrics.json',json.dumps(metrics,indent=2,ensure_ascii=False,allow_nan=False).encode()))
    return '。'.join(msg)+'。',results

def clean():
    for path in list(cache):
        if cache[path][0]<time.monotonic():del cache[path]

class API(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def reply(self,status,obj,mime='application/json; charset=utf-8'):
        data=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status)
        origin=self.headers.get('Origin','')
        if origin and urlsplit(origin).hostname in ('localhost','127.0.0.1','::1'):
            self.send_header('Access-Control-Allow-Origin',origin)
        self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
        self.send_header('Content-Type',mime)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(data)))
        try:
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:
            return
    def do_OPTIONS(self):self.reply(200,{})
    def do_GET(self):
        if self.path=='/health':return self.reply(200,{'ok':True})
        with mutex:
            clean()
            entry=cache.get(self.path)
        if not entry:return self.reply(404,{'error':'无此结果或已过期。'})
        self.reply(200,entry[1],entry[2])
    def do_POST(self):
        if self.path!='/process':return self.reply(404,{'error':'接口不存在。'})
        if not slot.acquire(False):return self.reply(429,{'error':'有任务正在运行，请稍后重试。'})
        try:
            origin=self.headers.get('Origin')
            require(not origin or urlsplit(origin).hostname in ('localhost','127.0.0.1','::1'),'请在本机课程前端使用。')
            length=int(self.headers.get('Content-Length',0))
            require(0<length<=6*1024**2,'请求为空或超过 6 MB。')
            require(self.headers.get_content_type()=='multipart/form-data','需要 multipart/form-data。')
            raw=('Content-Type: '+self.headers['Content-Type']+'\r\n\r\n').encode('ascii')+self.rfile.read(length)
            msg=BytesParser(policy=default).parsebytes(raw)
            fields={}
            for part in msg.iter_parts():
                name=part.get_param('name',header='content-disposition')
                require(name in ('method_id','parameters','audio','logo') and name not in fields,'字段无效或重复。')
                fields[name]=part.get_payload(decode=True)
                require(isinstance(fields[name],bytes),'文件格式无效。')
            text,items=compute(fields.pop('method_id').decode(),json.loads(fields.pop('parameters')),fields)
            artifacts=[]
            with mutex:
                clean()
                while len(cache)+len(items)>64:del cache[next(iter(cache))]
                for label,filename,data in items:
                    kind,mime={'.png':('image','image/png'),'.wav':('audio','audio/wav'),'.json':('json','application/json')}[Path(filename).suffix]
                    path='/results/'+secrets.token_urlsafe(18)+'/'+filename
                    cache[path]=(time.monotonic()+TTL,data,mime)
                    artifacts.append(dict(kind=kind,label=label,filename=filename,url=path))
            self.reply(200,dict(message=text,artifacts=artifacts))
        except (ValueError,KeyError,TypeError,wave.Error,EOFError,Image.DecompressionBombError,OSError) as ex:
            self.reply(400,{'error':str(ex) if isinstance(ex,ValueError) else '请检查 WAV、黑白 PNG 或输入字段。'})
        except subprocess.TimeoutExpired:
            self.reply(504,{'error':'单次处理超时，请检查主机负载。'})
        except Exception as ex:
            print(type(ex).__name__,file=sys.stderr)
            self.reply(500,{'error':'处理失败，请检查本地服务终端。'})
        finally:slot.release()

class LocalServer(ThreadingHTTPServer):
    def service_actions(self):
        with mutex:clean()

if __name__=='__main__':
    with LocalServer(('127.0.0.1',18541),API) as server:
        print('http://127.0.0.1:18541/health',flush=True)
        server.serve_forever()
