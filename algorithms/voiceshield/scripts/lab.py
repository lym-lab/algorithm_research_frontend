"""Local-only course lab. Audio stays in memory."""
from io import BytesIO
from base64 import b64encode
from threading import Lock
from functools import lru_cache
import numpy as np
import soundfile as sf
from flask import Flask, request, jsonify, render_template, send_file
from decode_a018 import load_model, ROOT, encode_aligned, decode_checked

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8*1024*1024
sample = ROOT/'projects/silentcipher/examples/colab/test.wav'
model = lru_cache(maxsize=1)(load_model)
lock = Lock()

@app.get('/')
def home():
    return render_template('lab.html')

@app.get('/sample')
def demo():
    return send_file(sample, mimetype='audio/wav')

def recovery(expected, decoded):
    if decoded is None or len(decoded)!=5 or any(not 0<=v<=255 for v in decoded):
        return dict(match=False, bit_errors=None, ber=None)
    errors=sum((a^b).bit_count() for a,b in zip(expected,decoded))
    return dict(match=errors==0,bit_errors=errors,ber=errors/40)

def envelopes(raw,saved):
    starts=np.arange(640)*len(raw)//640
    traces=[]
    for wave in (raw,saved,saved-raw):
        traces.append(np.stack([np.minimum.reduceat(wave,starts),np.maximum.reduceat(wave,starts)],axis=1).tolist())
    return traces

@app.post('/watermark')
def watermark():
    action = request.form.get('action')
    if action not in ('encode', 'decode'):
        return jsonify(error='请选择写入或检测。'),400
    if action=='encode':
        try:
            msg = list(map(int, request.form.get('message','').split()))
            if len(msg)!=5 or not all(0<=v<=255 for v in msg): raise ValueError
        except ValueError:
            return jsonify(error='请输入五个 0 到 255 的整数，用空格分隔。'),400
    return process_watermark(action, msg if action=='encode' else None, request.files.get('audio'))

def process_watermark(action,msg,file):
    if file is None and request.form.get('sample')!='1':
        return jsonify(error='未收到录音。'),400
    try:
        with sf.SoundFile(file.stream if file is not None else sample) as src:
            sr = src.samplerate
            if src.format!='WAV' or src.channels!=1 or not 8000<=sr<=48000 or not 5<=len(src)/sr<=30:
                raise ValueError
            x=src.read(dtype='float32')
        if not np.isfinite(x).all() or np.max(abs(x))>1 or not np.any(x): raise ValueError
    except (ValueError, RuntimeError, OSError):
        return jsonify(error='需要 5–30 秒、8–48 kHz、非静音的单声道 WAV。'),400
    with lock:
        net=model()
        info=dict(rate=sr,seconds=len(x)/sr)
        if action=='encode':
            try:
                y,sdr,info['extra_frames']=encode_aligned(net,x,sr,msg)
            except ValueError:
                return jsonify(error='输出长度或数值异常，未生成文件。'),422
            buf=BytesIO()
            sf.write(buf,y,sr,format='WAV',subtype='PCM_16')
            buf.seek(0)
            saved,sr=sf.read(buf,dtype='float32')
            info['waves']=envelopes(x,saved)
            x=saved
            info.update(audio=b64encode(buf.getvalue()).decode('ascii'),sdr=float(sdr))
        r=decode_checked(net,x,sr)
        if r.get('status'):
            info.update(message=list(map(int,r['messages'][0])),confidence=float(r['confidences'][0]))
        elif r.get('invalid_candidate'):
            info['invalid_candidate']=True
        if action=='encode': info.update(recovery(msg,info.get('message')))
        return jsonify(info)

import json, subprocess, sys, os, re
from pathlib import Path

def env_python(name, *, parent=None, platform=None):
    root=Path(sys.prefix).parent if parent is None else Path(parent)
    platform=os.name if platform is None else platform
    return root/name/('python.exe' if platform=='nt' else 'bin/python')

from a010_sample import samples

def history(key='single'):
    import csv, statistics
    base=ROOT/'results/A010'
    metrics=base/'verified_metrics.csv'
    if not metrics.is_file(): return {}
    item=samples().get(key)
    if not item: return {}
    source=item['source']
    cases={}
    with metrics.open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            if row['source']!=source or not row['run'].isdigit(): continue
            steps=int(row['steps'])
            path=base/row['run']/'protected.wav'
            if steps in (1,10,200) and path.is_file():
                cases.setdefault(steps,{})[row['run']]=(path,float(row['optimization_seconds']),float(row['snr_db']))
    summary={}
    for steps,entries in cases.items():
        times=[v[1] for v in entries.values()]
        scores=[v[2] for v in entries.values()]
        path,_,snr=entries[min(entries)]
        summary[steps]=dict(path=path,snr=snr,runs=len(entries),median=statistics.median(times),
                            low=min(scores),high=max(scores))
    return summary

@app.get('/history/<int:steps>')
def playback(steps):
    item=history(request.args.get('sample','single')).get(steps)
    if not item: return '',404
    return send_file(item['path'],mimetype='audio/wav')

@app.get('/voice')
def voice():
    choices=samples()
    key=request.args.get('sample','single')
    if key not in choices: return '示例未准备好，请检查音频和特征。',404
    rows=json.loads((ROOT/'results/A002/upstream_cpu_26.json').read_bytes())['results']
    return render_template('voice.html',text=choices[key]['text'],rows=rows,history=history(key),choices=choices,key=key)

@app.get('/libritts')
def libritts():
    item=samples().get(request.args.get('sample','single'))
    if not item: return '',404
    return send_file(item['path'],mimetype='audio/wav')

@app.post('/diagnose')
def diagnose():
    return process_diagnostic(request.form.get('variant'),request.files.get('audio'))

def process_diagnostic(variant,file,*,course=False):
    if variant not in ('wavlm','hubert'): return jsonify(error='请选择模型。'),400
    raw=file.read() if file is not None else (ROOT/'results/lesson02/resample_16k.wav').read_bytes()
    try:
        with sf.SoundFile(BytesIO(raw)) as f:
            if f.format!='WAV' or f.channels!=1 or f.samplerate!=16000 or not 1<=len(f)/16000<=30: raise ValueError
            x=f.read(dtype='float32')
            if not np.isfinite(x).all() or not np.any(x) or np.max(abs(x))>1: raise ValueError
    except (ValueError,RuntimeError,OSError):
        return jsonify(error='请使用 1–30 秒、16 kHz 单声道非静音 WAV。'),400
    py=env_python('mimicblocker')
    if not py.is_file(): return jsonify(error='未找到 mimicblocker 环境。'),503
    if not lock.acquire(blocking=False): return jsonify(error='模型忙，请稍后重试。'),409
    try:
        mode='--stdin-course' if course else '--stdin-diagnostic'
        p=subprocess.run([str(py),'-B',str(ROOT/'scripts/run_a002.py'),'--variant',variant,mode],input=raw,cwd=ROOT,capture_output=True,timeout=60)
        if p.returncode: return jsonify(error='诊断运行失败。'),500
        return jsonify(json.loads(p.stdout))
    except subprocess.TimeoutExpired:
        return jsonify(error='诊断超时。'),504
    finally:
        lock.release()

@app.post('/protect')
def protect():
    steps=request.form.get('steps')
    example=request.form.get('sample','single')
    return process_protection(example,steps)

def process_protection(example,steps):
    selected=samples().get(example)
    if not selected or (example!='single' and steps!='1'): return jsonify(error='无效的样本或步数。'),400
    if steps not in ('1','10'): return jsonify(error='请选择 1 或 10 步。'),400
    py=env_python('safespeech')
    if not py.is_file(): return jsonify(error='请先准备同目录下的 safespeech 环境。'),503
    if not lock.acquire(blocking=False): return jsonify(error='模型忙，请稍后重试。'),409
    try:
        p=subprocess.run([str(py),'-B','-X','utf8',str(ROOT/'scripts/run_a010.py'),'--steps',steps,'--sample',example],cwd=ROOT,capture_output=True,timeout=180)
        key=re.search(rb'^RUN_ID=(\d+)\r?$',p.stdout,re.M)
        if p.returncode or not key:
            app.logger.error('%r',p.stderr[-1200:]); return jsonify(error='处理失败，请检查终端。'),500
        folder=ROOT/'results/A010'/key[1].decode()
        report=json.loads((folder/'report.json').read_bytes())
        if report['source']!=selected['source']: return jsonify(error='结果与录音不一致。'),500
        from hashlib import sha256
        output=(folder/'protected.wav').read_bytes()
        hashes=report['reproduction']
        if (report['steps']!=int(steps) or hashes['input_sha256']!=sha256(selected['path'].read_bytes()).hexdigest()
                or hashes['output_sha256']!=sha256(output).hexdigest()
                or hashes['feature_sha256']!=sha256(selected['path'].with_suffix('.bert.pt').read_bytes()).hexdigest()):
            return jsonify(error='录音、特征或输出与本次报告不一致，已停止返回结果。'),500
        report['audio']=b64encode(output).decode('ascii')
        return jsonify(report)
    except subprocess.TimeoutExpired:
        return jsonify(error='处理超时，请先尝试单步。'),504
    finally:
        lock.release()

from course_adapter import attach
attach(app, process_watermark, process_diagnostic, process_protection, samples)

if __name__=='__main__':
    app.run(host='127.0.0.1',port=7860,debug=False)
