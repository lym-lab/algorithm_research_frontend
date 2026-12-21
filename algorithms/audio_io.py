"""Shared I/O for the course API. Uploaded names never become filesystem paths."""
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CHECKS = json.loads((HERE/"checksums.json").read_text("utf8"))


@lru_cache(None)
def checked(name):
    path = HERE/"models"/name
    if not path.is_file():
        raise FileNotFoundError(name)
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=CHECKS[name]:
            raise RuntimeError(f"文件摘要不符 {name}")
    return path


def read(data):
    try:
        with sf.SoundFile(io.BytesIO(data)) as f:
            rate = f.samplerate
            if f.format not in {"WAV","WAVEX","FLAC"} or f.channels not in (1,2):
                raise ValueError("请使用单声道或双声道 WAV、FLAC 文件。")
            if not 8000 <= rate <= 96000 or not rate <= f.frames <= rate*30:
                raise ValueError("音频应为 1–30 秒，采样率 8–96 kHz。")
            x = f.read(30*rate,dtype="float32",always_2d=True).mean(1)
    except sf.LibsndfileError as e:
        raise ValueError("无法解码文件，请选择有效的 WAV 或 FLAC。") from e
    if len(x)<rate or not np.isfinite(x).all() or np.std(x)<1e-6 or np.max(np.abs(x))>1.01:
        raise ValueError("音频不完整、接近静音或幅度越界。")
    return x,rate


def wav(x,rate,subtype="PCM_16"):
    stream = io.BytesIO()
    sf.write(stream,x,rate,format="WAV",subtype=subtype)
    data = stream.getvalue()
    return data,read(data)[0]


def snr(x,y):
    power = float(np.sum(x.astype(float)**2))
    delta = float(np.sum((x.astype(float)-y)**2))
    return round(10*np.log10(power/max(delta,1e-15)),2)


def graphic(title,summary,rows,legend):
    """Two-dimensional bit / segment diagnostics from decoded data, no user text."""
    im = Image.new("RGB",(1000,180+len(rows)*91),"#f5f7fb")
    draw = ImageDraw.Draw(im)
    def label(x,y,text,size,color="#162338"):
        draw.text((x,y),text,fill=color,font=ImageFont.load_default(size=size))
    label(40,23,title,22,"#0967cc")
    label(40,59,summary,32)
    for j,(name,marks) in enumerate(rows):
        y=120+91*j
        label(40,y,name,19)
        step=920/len(marks)
        for i,mark in enumerate(marks):
            x=40+i*step
            draw.rounded_rectangle((x,y+33,x+step-min(3,step*.2),y+69),2,
                                   fill={1:"#086ad3",0:"#d1d8e3",-1:"#df601a"}[mark])
    label(40,130+91*len(rows),legend,18,"#48566b")
    stream=io.BytesIO()
    im.save(stream,"PNG")
    return stream.getvalue()
