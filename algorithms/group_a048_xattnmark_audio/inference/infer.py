"""Standalone inference. Input and output WAVs are mono 16 kHz signed PCM16."""
import argparse, hashlib, json, sys, wave
from pathlib import Path
import numpy as np
import torch
SR=16000


def read_wav(path):
    with wave.open(str(path),"rb") as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getcomptype())!=(SR,1,2,"NONE"):
            raise ValueError("Expected mono PCM16 WAV at 16000 Hz")
        n=f.getnframes()
        if not SR<=n<=60*SR:raise ValueError("Use 1 to 60 seconds")
        raw=f.readframes(n)
        if len(raw)!=2*n:raise ValueError("Truncated WAV")
        return np.frombuffer(raw,dtype='<i2').astype(np.float32)/32768


def write_wav(path,y):
    if not np.isfinite(y).all():raise ValueError("Invalid samples")
    pcm=np.rint(y*32768).clip(-32768,32767).astype('<i2')
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,SR,0,"NONE","not compressed"))
        f.writeframes(pcm.tobytes())


class Watermarker:
    def __init__(self, model_dir, device="cpu"):
        model_dir = Path(model_dir).resolve()
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        release = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        if (release["source_sha256"] != self.metadata["sha256"] or
                release["step"] != self.metadata["step"] or release["model"] != self.metadata["model"]):
            raise ValueError("Model export does not match the calibrated metadata")
        weights = model_dir / "ema.pt"
        with weights.open("rb") as stream:
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != release["ema_sha256"]:
            raise ValueError("EMA weights do not match the release checksum")
        sys.path.insert(0, str(model_dir))
        try:
            from model import ModelConfig, XAttnMark
        finally:
            sys.path.pop(0)
        self.device = device
        self.ema_sha256 = digest.hexdigest()
        self.model = XAttnMark(ModelConfig.from_dict(release["model"]))
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model.to(device).eval()

    def chunks(self,x):
        if x.ndim!=1 or not SR<=len(x)<=60*SR or not np.isfinite(x).all():
            raise ValueError("Expected finite mono waveform, 1 to 60 seconds")
        z=torch.as_tensor(x,dtype=torch.float32,device=self.device)
        return torch.nn.functional.pad(z,(0,(-len(x))%SR)).reshape(-1,1,SR).split(8)

    @torch.inference_mode()
    def embed(self,x,message):
        if type(message)!=int or not 0<=message<=65535:raise ValueError("Expected 16-bit integer")
        bits=torch.tensor([int(v) for v in f"{message:016b}"],device=self.device)
        audio=[]
        for b in self.chunks(x):
            wm,_=self.model.generator.get_watermark(b,bits.repeat(len(b),1))
            audio.append(b+wm)
        return torch.cat(audio).flatten()[:len(x)].cpu().numpy()

    @torch.inference_mode()
    def detect(self,x):
        results=[self.model.detector(b) for b in self.chunks(x)]
        score=float(torch.cat([r["detection_prob"] for r in results]).mean())
        logits=torch.cat([r["msg_logits"] for r in results]).mean(0)
        bits="".join(str(int(v)) for v in (logits>0).tolist())
        threshold=self.metadata["thresholds"]["identity"]
        hit=score>=threshold
        return dict(score=score,threshold=threshold,detected=hit,raw_bits=bits,
                    message=int(bits,2) if hit else None)


def process(model,source,output=None,message=None):
    x=read_wav(source)
    result={"input":model.detect(x)}
    if output is not None:
        if Path(output).resolve()==Path(source).resolve():raise ValueError("Choose a separate output WAV")
        y=model.embed(x,message)
        write_wav(output,y)
        decoded=model.detect(read_wav(output))
        result.update(requested=message,output=decoded,verified=decoded["message"]==message,
            clipped_fraction=float(np.mean((y < -1)|(y > 32767/32768))))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("source")
    p.add_argument("--output")
    p.add_argument("--message",type=int,default=2026)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--report")
    args=p.parse_args()
    if args.report and Path(args.report).resolve() in [Path(v).resolve() for v in (args.source,args.output) if v]:
        p.error("Choose a separate report path")
    torch.set_num_threads(2)
    report=process(Watermarker(args.model_dir, args.device),args.source,args.output,args.message)
    text=json.dumps(report,indent=2,allow_nan=False)
    if args.report:Path(args.report).write_text(text)
    print(text)
