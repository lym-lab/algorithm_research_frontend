"""Local HTTP adapter for the course frontend. Retains four jobs in RAM."""
from base64 import b64decode
from collections import deque
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import io, json, re, secrets
import soundfile as sf
import torch
import compare, fade_frame
from audio import load, parse_bits, bitstring
from audio_data import read

ROOT = Path(__file__).resolve().parent
ORIGINS = {f'http://{host}:{port}' for host in ('127.0.0.1','localhost') for port in (5173,4173)}
LIMIT = 16 * 1024 * 1024


def process(net, raw, params):
    if not 0 < len(raw) <= LIMIT:
        raise ValueError('文件须在 16 MiB 以内')
    info = sf.info(io.BytesIO(raw))
    # MP3 frame padding can make a nominal 30 s clip slightly longer.
    max_duration = 30.05 if info.format == 'MP3' else 30
    if (info.format not in ('WAV','WAVEX','FLAC','MP3') or info.channels not in (1,2)
            or not 8000 <= info.samplerate <= 96000 or not 500000/44100 <= info.duration <= max_duration):
        raise ValueError('音频时长 %.3f 秒。请选择 11.34–30 秒、8–96 kHz 的单声道或双声道 WAV、MP3、FLAC，建议截取 12–29 秒。'%info.duration)
    if not isinstance(params,dict) or set(params) != {'mode','bits','lag','fade','order'}:
        raise ValueError('请按方法配置填写参数')
    mode,bits,k,fade,order = (params[n] for n in ('mode','bits','lag','fade','order'))
    if mode not in ('compare','read') or type(k)!=int or abs(k)>70000 or fade not in ('clean',*fade_frame.PROFILES) or order not in ('first','last'):
        raise ValueError('模式、偏移、音量曲线或处理顺序无效')
    x = compare.frame(read(io.BytesIO(raw)))
    files = {}
    if mode == 'read':
        with torch.inference_mode():
            pred,lag,curve = fade_frame.extract(net,x)
        result = dict(bits=bitstring(pred),lag=lag,profile=curve)
        groups = ' '.join(result['bits'][i:i+10] for i in range(0,100,10))
        message = '改进版预测（每组 10 位，连续序列见报告，不能据此判断水印存在） '+groups
    else:
        if not isinstance(bits,str) or not re.fullmatch('[01]{100}',bits):
            raise ValueError('请输入恰好 100 位 0 或 1')
        result = compare.compare(net,x,parse_bits(bits,'cpu'),k,fade,order)
        for name in ('base','combined'):
            files[name+'.wav'] = b64decode(result[name].pop('audio'))
        scores = [sum(i==j for i,j in zip(bits,v)) for v in
                  (result['base']['bits'],result['syncOnly'],result['combined']['bits'])]
        result.update(parameters=params,correct_bits=dict(zip(('base','sync','combined'),scores)))
        message = '100 位中，原始复现读对 %d 位，仅同步 %d 位，同步加补偿 %d 位。'%tuple(scores)
    files['report.json'] = json.dumps(result,ensure_ascii=False,indent=2).encode()
    return message,files


class Handler(BaseHTTPRequestHandler):
    def send(self,status,body,kind='application/json'):
        if isinstance(body,dict):
            body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(status)
        origin=self.headers.get('Origin')
        if origin in ORIGINS:
            self.send_header('Access-Control-Allow-Origin',origin)
            self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
            self.send_header('Access-Control-Allow-Headers','Content-Type')
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send(204,b'')

    def do_GET(self):
        if self.path=='/health':
            return self.send(200,{'method_id':'a074','device':'cpu'})
        for job in self.server.jobs:
            if self.path in job:
                return self.send(200,*job[self.path])
        self.send(404,{'error':'结果已过期，请重新处理'})

    def do_POST(self):
        if self.path!='/process':
            return self.send(404,{'error':'接口地址错误'})
        if self.headers.get('Origin') and self.headers['Origin'] not in ORIGINS:
            return self.send(403,{'error':'请使用本机 5173 或 4173 端口的课程前端'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=LIMIT+65536:
                raise ValueError('请上传 16 MiB 以内的音频')
            head='Content-Type: '+self.headers.get('Content-Type','')+'\r\n\r\n'
            form=BytesParser(policy=default).parsebytes(head.encode()+self.rfile.read(size))
            fields={}
            for part in form.iter_parts():
                key=part.get_param('name',header='content-disposition')
                if key in fields or key not in ('audio','method_id','parameters') or part.is_multipart():
                    raise ValueError('表单字段有误')
                fields[key]=part.get_payload(decode=True)
            if fields.get('method_id')!=b'a074' or not fields.get('audio'):
                raise ValueError('请选择 A074 并上传音频')
            params=json.loads(fields.get('parameters',b'{}'))
            message,files=process(self.server.net,fields['audio'],params)
        except (RuntimeError,TypeError,OverflowError,json.JSONDecodeError,UnicodeError):
            return self.send(400,{'error':'无法解码音频或参数，请检查格式并重试'})
        except ValueError as e:
            return self.send(400,{'error':str(e)})
        prefix='/files/'+secrets.token_hex(12)+'/'
        job,items={},[]
        labels={'base.wav':'原始复现','combined.wav':'同步加补偿','report.json':'水印提取报告'}
        for name,data in files.items():
            audio=name.endswith('.wav')
            job[prefix+name]=(data,'audio/wav' if audio else 'application/json')
            items.append(dict(kind='audio' if audio else 'json',url=prefix+name,label=labels[name],filename=name))
        self.server.jobs.append(job)
        self.send(200,dict(message=message,artifacts=items))


if __name__=='__main__':
    torch.set_num_threads(4)
    net,n=load(ROOT/'runs/night_2000/best.pt','cpu')
    if n!=500000:
        raise ValueError('请选择正式权重')
    with HTTPServer(('127.0.0.1',8078),Handler) as server:
        server.net,server.jobs=net,deque(maxlen=4)
        print('http://127.0.0.1:8078/health',flush=True)
        server.serve_forever()
