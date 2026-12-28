"""Call upstream process_audio_file; keep abnormal outputs in RAM only."""
from pathlib import Path
from io import BytesIO
from unittest.mock import patch
import hashlib, sys, json
import torch, torchaudio
from run_a002 import ROOT, MODEL, HASHES
sys.path.insert(0, str(MODEL))
import single_audio_inference as upstream

sources = [ROOT/'results/lesson02/resample_16k.wav', ROOT/'projects/SafeSpeech/data/LibriTTS/5339/5339_14134_000092_000000.wav']
torch.set_num_threads(4)
results = []
real_save = torchaudio.save
for variant, digest in HASHES.items():
    path=MODEL/'checkpoints'/f'generator_{variant}.pth'
    data=path.read_bytes()
    assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==digest
    net = upstream.NoiseEncoder()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    net.eval()
    for source in sources:
        x, sr = torchaudio.load(str(source))
        trace=[]
        hook=net.register_forward_hook(lambda m, i, o: trace.append(o.detach().clone()))
        buf=BytesIO()
        def save(name,wave,rate):
            real_save(buf,wave,rate,format='wav',backend='soundfile')
        with patch.object(torchaudio,'save',save):
            upstream.process_audio_file(net,str(source),'memory.wav','cpu')
        hook.remove()
        buf.seek(0)
        saved, out_sr=torchaudio.load(buf,format='wav',backend='soundfile')
        assert sr==out_sr and saved.shape==x.shape and torch.isfinite(saved).all()
        raw=trace[0]
        results.append(dict(variant=variant,file=source.name,rate=sr,frames=x.shape[-1],noise_min=raw.min().item(),noise_max=raw.max().item(),minus_one_count=int((raw==-1).sum()),mean_delta=(saved-x).mean().item()))
out=ROOT/'results/A002/upstream_cpu_26.json'
report={'torch':torch.__version__,'torchaudio':torchaudio.__version__,'results':results}
print(json.dumps(report,indent=2))
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    if json.loads(out.read_text(encoding='utf8')) != report:
        from time import time_ns
        out = out.with_name(f'upstream_cpu_26_{time_ns()}.json')
if not out.exists():
    with out.open('x',encoding='utf8') as f: json.dump(report,f,indent=2)
print('Report:', out.relative_to(ROOT))
