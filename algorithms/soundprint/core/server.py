"""Run from the audio-watermark project with its existing Python environment."""
import base64, os
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Lock
import time
import traceback

import numpy as np
import soundfile as sf
import torch

sys.path.append(str(Path.cwd()))
from full_weights import load_version, RELEASE, FINAL
from backends import RATE, SAMPLES, Timbre, load_audio, load_codec
from run import CODECS, build_model, load_trained, read_manifest, sha256
from types import SimpleNamespace

WEB = Path.cwd() / "web"
ROOT = Path("codex-ljspeech-full")
CACHE = ROOT / "cache"
STAGE = ROOT / "l1-stage5"
MANIFEST = read_manifest(CACHE)
EXAMPLE = ROOT / "LJSpeech-1.1/wavs" / next(r["source"] for r in MANIFEST["rows"] if r["split"] == "val")
FULL_EXAMPLE = WEB / 'LJ001-0039.wav'
DEVICE = 'cuda' if os.getenv('SOUNDPRINT_GPU')=='1' and torch.cuda.is_available() else 'cpu'
LOCK = Lock()
torch.set_num_threads(3)
torch.set_num_interop_threads(1)


def audio_data(wave):
    buf = io.BytesIO()
    sf.write(buf, wave.squeeze().cpu().numpy(), RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


@lru_cache(maxsize=2)
def decoder(length=30):
    if length == 10:
        path=WEB.parents[1]/'paper/timbre-jan.pth.tar'
        if sha256(path)!='5a52dad52607ca7e00c6498c142fbeb3d450acb3dbcbe5fba08962fd2114eaf4':
            raise ValueError("10 位模型校验失败")
        return Timbre(Path("timbre-min"),path,DEVICE,num_bits=10)
    if length != 30:
        raise ValueError("请选择 10 或 30 位")
    path = Path("assets/timbre.pth.tar")
    if sha256(path) != MANIFEST["timbre_sha256"]:
        raise ValueError("Timbre 权重校验失败")
    return Timbre(Path("timbre-min"), path, "cpu")


@lru_cache(maxsize=4)
def codec_model(name, device):
    return load_codec(name, device, Path("ljspeech-500/dac.pth"))


@lru_cache(maxsize=3)
def trained(name):
    folder = STAGE / "models"
    if sha256(folder / f"{name}.pt") != json.loads((STAGE / "holdout" / "experts.json").read_bytes())["model_sha256"][name]:
        raise ValueError("模型权重校验失败")
    return load_trained(SimpleNamespace(cache=CACHE, models=folder, device="cpu"), name, RATE)


ARCHIVE={
 ('dac',1):(ROOT/'first-epoch/models/dac.pt','0413d1406ba919fb685e3f3f22cb1b23644f4499b9727c021675905f913c8ce3'),
 ('dac',20):(Path('dac20.pt'),'ddff03edcea0c7684e776298b3c99b2f642328937d17d8806ad69aee7cc3811c'),
 ('encodec',20):(ROOT/'paper-track/encodec/archive-20-5370ff33f903.pt','5370ff33f9033950efe0f0d8ba94ec11fbfaffe1b05b54c1c577e6df021b2b82'),
 ('encodec',26):(ROOT/'paper-track/encodec/best-before-close.pt','20ff368ab5d2bc4ecba1ce2449eb61706aee550789ccd893553594935d7099f6')
}
def rounds():
    options={'10':{'dac':[20,16,6],'encodec':[20,14]},'30':{'dac':[5],'encodec':[5]}}
    if Path('full10/encodec/best-exact.pt').is_file():
        options['10']['encodec'].append(13)
    for (codec,e),(path,_) in ARCHIVE.items():
        if path.is_file(): options['30'][codec].append(e)
    return options

@lru_cache(maxsize=2)
def historical(codec,epoch):
    if epoch==5:
        return trained(codec),json.loads((STAGE/'holdout'/'experts.json').read_bytes())['model_sha256'][codec]
    if (codec,epoch) not in ARCHIVE:
        raise ValueError('自动识别为 '+codec+'，该专家无所选轮次，请切换到第 5 轮。')
    path,expected=ARCHIVE[codec,epoch]
    if not path.is_file() or sha256(path)!=expected:
        raise ValueError('历史权重校验失败')
    state=torch.load(path,map_location='cpu',weights_only=True)
    if (state['kind'],state['epoch'],state['preset'],state['cache_sha256'])!=(codec,epoch,'nine-level',sha256(CACHE/'manifest.json')):
        raise ValueError('历史权重配置不符')
    model=build_model(codec,state['preset'],RATE)
    model.load_state_dict(state['model'],strict=True)
    return model.eval(),expected

def infer(x,w):
    u=(x[:,:w['dim']]-w['mu'])/w['sd']
    z=u@w['coef']+w['bias']
    if 'tri' not in w:
        if 'coupling' in w:
            q=z.tanh()
            for i in range(6):
                logits=z-w['strength']*(q@w['coupling'])
                q=.5*q+.5*logits.tanh()
            z=logits
        return z>0
    # Rank candidate 30-bit messages by the fitted conditional feature likelihood.
    R=w['tri']
    obs=torch.linalg.solve_triangular(R.T,z.T,upper=False).T
    assert torch.isfinite(obs).all()
    parts=[]
    for batch in obs.split(8):
        n=len(batch)
        cost=torch.zeros(n,1,dtype=x.dtype)
        paths=torch.zeros(n,1,30,dtype=x.dtype)
        for i in reversed(range(30)):
            residual=batch[:,None,i]-(paths*R[i]).sum(-1)*w['scale']
            diag=R[i,i]*w['scale']
            choices=torch.stack([cost+(residual+diag).square(),cost+(residual-diag).square()],-1).flatten(1)
            cost,ix=choices.topk(min(w.get('width',256),choices.shape[1]),largest=False)
            paths=paths.gather(1,(ix//2)[:,:,None].expand(-1,-1,30))
            paths[:,:,i]=(ix%2)*2-1
        parts.append(paths[:,0,:]>0)
    return torch.cat(parts)
@lru_cache(maxsize=2)
def readout(name):
    file=WEB/(name+'.pt')
    if sha256(file)!=json.loads((WEB/'hashes.json').read_bytes())[name]:
        raise ValueError('扩展模型权重校验失败')
    return torch.load(file,map_location='cpu',weights_only=True)

def enhanced(t,direct,selected):
    h=t.decoder.EX(direct).squeeze(1)
    m=h.mean(2)
    z=t.decoder.msg_linear_out(m[:,None,:]).flatten()
    x=torch.cat([z,m.flatten(),h.std(2).flatten()])[None].double()
    return infer(x,readout(selected))

def spectrum(magnitude):
    # A shared scale across all panels preserves differences between stages.
    small = torch.nn.functional.interpolate(magnitude, size=(128, 320), mode="area")
    db = 20 * small.clamp_min(1e-6).log10()
    pixels = ((db + 65) * 255 / 95).clamp(0, 255).byte().squeeze().flip(0)
    return base64.b64encode(pixels.cpu().numpy().tobytes()).decode()


@torch.inference_mode()
def process(path, codec, message, blend, version=None):
    started = time.monotonic()
    timbre = decoder(len(message))
    full=len(message)==10
    device=DEVICE if full else 'cpu'
    timing={}
    audio=load_audio(path,timing).to(device)
    if not torch.isfinite(audio).all() or audio.abs().max() < 1e-6:
        raise ValueError("音频片段为空或静音，请更换文件")
    bits=torch.tensor([[int(v) for v in message]],device=device,dtype=torch.long if full else torch.bool)
    marked=timbre.embed(audio,bits)
    compressed=codec_model(codec,device)(marked)
    if full:
        selected=codec
        epoch=version if version is not None else 20
        expert,weight_hash=load_version(codec,device,epoch)
        probability=None
    else:
        probabilities=trained("router")(compressed).softmax(dim=1)[0]
        selected=CODECS[int(probabilities.argmax())]
        probability=float(probabilities.max())
        epoch=version or 5
        expert,weight_hash=historical(selected,epoch)
    direct=timbre.magnitude(compressed)
    restored=torch.lerp(direct,timbre.restore_magnitude(direct,expert),blend)
    def decode(mag):
        return timbre._hard_bits(timbre.decode_magnitude(mag))
    if full:
        predictions=[decode(timbre.magnitude(marked)),decode(direct),decode(restored)]
    else:
        predictions=[timbre.bits(marked),timbre.bits(compressed),decode(restored),enhanced(timbre,direct,selected)]
    decoded = ["".join(str(int(bit)) for bit in pred[0].tolist()) for pred in predictions]
    return dict(codec=codec, selected=selected, probability=probability, message=message,
                length=len(message), decoded=decoded, blend=blend, timing=timing, model=("fig2-full10-l1" if (codec,epoch) in FINAL else "fig2-full10-best-blend") if full else f"l1-stage{epoch}", epoch=epoch, weight_sha256=weight_hash, routing="known" if full else "auto", device=device, sample_rate=RATE, samples=SAMPLES,
                elapsed=round(time.monotonic() - started, 2), source=audio_data(audio),
                marked=audio_data(marked), compressed=audio_data(compressed),
                spectra=[spectrum(x) for x in (timbre.magnitude(marked), direct, restored)])


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime="application/json; charset=utf-8"):
        body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.reply(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            self.reply(200, dict(example=EXAMPLE.name, busy=LOCK.locked(), model="soundprint-v2", rounds=rounds(), full_example=FULL_EXAMPLE.name, full10={k:20 for k in RELEASE}, device=DEVICE))
        elif self.path == "/api/example":
            self.reply(200, EXAMPLE.read_bytes(), "audio/wav")
        else:
            self.reply(404, dict(error="资源不存在"))

    def do_POST(self):
        if self.path != "/api/run" or self.headers.get("X-Lab-Request") != "1":
            return self.reply(403, dict(error="请求无效"))
        if not LOCK.acquire(blocking=False):
            return self.reply(409, dict(error="正在处理另一条音频，请稍后再试"))
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 <= size <= 12 * 1024 * 1024:
                raise ValueError("音频文件须小于 12 MB")
            codec = self.headers.get("X-Codec")
            message = self.headers.get("X-Message", "")
            strength = self.headers.get("X-Blend")
            if codec not in CODECS or not re.fullmatch("(?:[01]{10}|[01]{30})", message) or strength not in ("0.25", "1"):
                raise ValueError("请确认编码器、混合权重和 10 或 30 位水印")
            with TemporaryDirectory() as tmpdir:
                path = FULL_EXAMPLE if len(message)==10 else EXAMPLE
                if size:
                    path = Path(tmpdir) / "input.wav"
                    path.write_bytes(self.rfile.read(size))

                    info = sf.info(path)
                    if (info.format not in ("WAV", "WAVEX", "FLAC") or not 1 <= info.channels <= 2
                            or not 8000 <= info.samplerate <= 96000 or not 0 < info.duration <= 60):
                        raise ValueError("请上传 60 秒内的单声道或双声道 WAV / FLAC，采样率 8–96 kHz")
                version=self.headers.get("X-Epoch")
                if version is not None and version not in map(str,rounds()[str(len(message))][codec]):
                    raise ValueError("模型版本无效")
                result = process(path, codec, message, float(strength), int(version) if version else None)
            if not size: result['filename']=path.name
            self.reply(200, result)
        except (ValueError, sf.LibsndfileError) as err:
            self.reply(400, dict(error=str(err) if isinstance(err, ValueError) else "文件读取失败，请检查音频格式"))
        except Exception:
            traceback.print_exc()
            self.reply(500, dict(error="模型推理失败，请检查本地服务日志"))
        finally:
            LOCK.release()


if __name__ == "__main__":
    print("Watermark demo on 127.0.0.1:18768", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 18768), Handler).serve_forever()
