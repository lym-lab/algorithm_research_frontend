import io,json,sys,time,secrets,threading
from pathlib import Path
root=Path(__file__).resolve().parent

sys.path[:0]=[str(root/"src"),str(root/"scripts")]
import torch,soundfile as sf
import torchaudio, math
from models.speaker_encoder import SpeakerEncoder
from attack.spectral import generate,SpectralDomain
def normalize_rms(waveform, db_level=-27.):
    if (waveform.ndim != 2 or not waveform.is_floating_point()
            or not torch.isfinite(waveform).all() or not -99 <= db_level <= 0):
        raise ValueError("Expected finite floating waveform and -99 <= RMS dB <= 0")
    power = waveform.square().mean(dim=-1, keepdim=True)
    if (power <= 1e-12).any():
        raise ValueError("Cannot RMS-normalize silent audio")
    return waveform * (10 ** (db_level / 20)) / power.sqrt()

def canonical_reference(waveform, sample_rate, seconds=6., db_level=-27.):
    if (waveform.ndim not in (1, 2) or not waveform.is_floating_point()
            or not torch.isfinite(waveform).all() or not 8000 <= sample_rate <= 192000
            or not 3 <= seconds <= 30 or waveform.shape[0] < sample_rate * 3
            or waveform.shape[0] > sample_rate * 60):
        raise ValueError("Expected finite 3–60 second audio, 8–192 kHz; crop 3–30 seconds")
    if waveform.ndim == 2:
        if not 1 <= waveform.shape[1] <= 2:
            raise ValueError("Expected mono or stereo [samples, channels]")
        waveform = waveform.mean(dim=1)
    if sample_rate != 16000:
        waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
    waveform = normalize_rms(waveform[:round(16000 * seconds)].unsqueeze(0), db_level)
    if waveform.abs().max() > 1:
        raise ValueError("Requested RMS would exceed the waveform range")
    return waveform

def embed_waveform(encoder, waveform, num_frames=250, num_eval=10):
    normalized = normalize_rms(waveform, encoder.config.audio.db_level)
    return encoder.compute_embedding(normalized, num_frames=num_frames, num_eval=num_eval)
from fastapi import FastAPI,Request,Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

app=FastAPI()
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver"])
origins=[f"http://{h}:{p}" for h in ("localhost","127.0.0.1") for p in (5173,4173)]
app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=["POST","GET"],allow_headers=["*"])
cache={}
lock=threading.Lock()

def protect(data,steps):
    with sf.SoundFile(io.BytesIO(data)) as f:
        if f.format!="WAV" or f.channels not in (1,2) or not 8000<=f.samplerate<=192000 or not 3<=len(f)/f.samplerate<=60:
            raise ValueError()
        clean=canonical_reference(torch.from_numpy(f.read(dtype="float32")),f.samplerate)
    cfg=json.loads((root/"configs/week3.json").read_text())
    torch.set_num_threads(cfg["threads"])
    settings=next(x for x in cfg["attacks"] if x["name"]=="ifgsm")
    settings.update(epsilon=.02,alpha=.0004,iterations=steps)
    enc=SpeakerEncoder(root/cfg["model_dir"])
    wave,_,_=generate(clean,lambda x:embed_waveform(enc,x),SpectralDomain(**cfg["spectral"]),settings,cfg["seed"])
    out=io.BytesIO()
    sf.write(out,wave.detach().cpu().flatten().numpy(),16000,format="WAV",subtype="FLOAT")
    return out.getvalue()

def fail(msg,status=400):
    return JSONResponse({"error":msg},status_code=status)

@app.post("/process")
async def process(request:Request):
    if request.headers.get("origin") not in [None,*origins]:
        return fail("来源不允许",403)
    if not request.headers.get("content-length","").isdigit() or int(request.headers["content-length"])>22000000:
        return fail("请求过大或没有长度",413)
    try:
        async with request.form() as form:
            params=json.loads(form["parameters"])
            steps=params["iterations"]
            if form["method_id"]!="asvp_a033" or set(params)!={"iterations"} or type(steps)!=int or not 1<=steps<=50:
                raise ValueError()
            data=await form["reference"].read(20971521)
            if len(data)>20971520:
                raise ValueError()
    except Exception:
        return fail("请检查 WAV 和迭代次数")
    if not lock.acquire(False):
        return fail("正在处理其他录音",429)
    try:
        result=await run_in_threadpool(protect,data,steps)
    except (ValueError,sf.LibsndfileError):
        return fail("请使用 3–60 秒、8–192 kHz 的单声道或双声道 WAV")
    except Exception:
        return fail("处理失败，请检查模型与环境",500)
    finally:
        lock.release()
    key=secrets.token_hex(16)
    if len(cache)>=20:
        cache.pop(next(iter(cache)))
    cache[key]=result
    import asyncio
    asyncio.get_running_loop().call_later(600,cache.pop,key,None)
    return {"message":"保护完成","artifacts":[{"kind":"audio","label":"保护语音","filename":"protected.wav","url":"/audio/"+key}]}

@app.get("/audio/{key}")
def audio(key:str):
    data=cache.get(key)
    return Response(data,media_type="audio/wav",headers={"Cache-Control":"no-store"}) if data else fail("结果已过期",404)

