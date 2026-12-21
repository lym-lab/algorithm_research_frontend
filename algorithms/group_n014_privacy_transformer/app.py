import io, json, secrets, wave, os
from pathlib import Path
from collections import OrderedDict
import torch
import torchaudio as ta
from flask import Flask, request, jsonify
from train import Privacy, Probe
from prepare import read_audio

METHOD = "group_n014_privacy_transformer"
ROOT = Path(os.environ.get("N014_ROOT", "."))
RUN = ROOT / "five_seeds/seed_42"
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=2*1024**2, JSON_SORT_KEYS=False)
reports = OrderedDict()
torch.set_num_threads(4)
encoder = ta.pipelines.HUBERT_BASE.get_model(dl_kwargs={"model_dir": str(ROOT)}).eval()

def load(name):
    return torch.load(RUN / (name+".pt"), map_location="cpu", weights_only=True)

setup = load("setup")

@torch.no_grad()
def analyze(raw, mode, seed):
    x = ta.functional.resample(read_audio(raw),8000,16000)[None]
    if not 1600 <= x.size(1) <= 80000:
        raise ValueError()
    layers,_ = encoder.extract_features(x)
    x = torch.stack([h.mean(1) for h in layers],1)
    x = (x-setup['mean'])/setup['std']
    report = dict(mode=mode, seed=seed, scope="FSDD closed set only. Scores are not privacy guarantees.")
    for key in dict.fromkeys(['raw',mode]):
        z = x
        if key != 'raw':
            model = Privacy(768)
            model.load_state_dict(load('private' if key=='single' else key))
            ids = torch.randint(6,(1,12),generator=torch.Generator().manual_seed(seed))
            if key=='single':
                ids = ids[:,:1].expand_as(ids)
            if key=='no_id':
                ids.zero_()
            z = model.eval()(x,ids)
        result = {}
        for i,(label,k) in enumerate([('digit',10),('speaker_index',6)]):
            clf = Probe(768,k)
            clf.load_state_dict(load(f'{key}_{i}'))
            probs = clf.eval()(z).softmax(1)[0]
            result[label] = int(probs.argmax())
            result[label+'_probabilities'] = [round(v,6) for v in probs.tolist()]
        report[key] = result
    return report

@app.after_request
def cors(res):
    origin = request.headers.get("Origin")
    if origin in ("http://127.0.0.1:5173","http://localhost:5173"):
        res.headers['Access-Control-Allow-Origin'] = origin
        res.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        res.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    res.headers['Cache-Control'] = 'no-store'
    return res

@app.post('/process')
def process():
    try:
        if request.form.get("method_id") != METHOD:
            raise ValueError()
        params = json.loads(request.form["parameters"])
        if not isinstance(params,dict) or set(params)!={'mode','seed'}:
            raise ValueError()
        mode,seed = params['mode'],params['seed']
        if mode not in ('raw','single','private','no_id') or type(seed)!=int or not 0<=seed<=65535:
            raise ValueError()
        result = analyze(request.files['input_file'].read(),mode,seed)
    except (ValueError,KeyError,AssertionError,EOFError,wave.Error):
        return jsonify(message="Expected mono PCM16 WAV, 8 kHz, 0.1–5 s and valid mode/seed"),400
    token = secrets.token_hex(16)
    reports[token] = result
    if len(reports)>32:
        reports.popitem(last=False)
    return jsonify(message="分析完成，请下载 JSON 查看预测",artifacts=[
        dict(kind='json',label='数字与身份分类结果',filename='prediction.json',url='/reports/'+token)])

@app.get('/reports/<token>')
def get_report(token):
    if token not in reports:
        return jsonify(message='Expired'),404
    return jsonify(reports[token])

if __name__=='__main__':
    app.run(host='127.0.0.1',port=8014,threaded=False)
