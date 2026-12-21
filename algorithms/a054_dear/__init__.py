"""DeAR v17 · 100-bit embed, readback and direct extraction."""
from functools import lru_cache
import numpy as np
import torch
from audio_io import checked, graphic, snr, wav
from .embed import embed_signal, load_model
from .extract import extract_signal
from .wm import payload_to_bits


@lru_cache(None)
def network():
    return load_model(str(checked("v17.pt")),"cpu")[0]


@torch.inference_mode()
def process(x,rate,p):
    if p["operation"] in ("field_music","field_speech"):
        from .field import process_field
        return process_field(network(),x,rate,p,graphic)
    text=p.get("payload","").strip()
    encode=p["operation"]=="embed"
    if len(text.encode("utf8"))>11 or (encode and not text):
        raise ValueError("嵌入时请填写 1–11 个 UTF-8 字节，中文通常最多 3 个汉字。")
    if not encode and p["channel"]!="clean":
        raise ValueError("提取已有文件时请将信道设为原样。")
    expected=payload_to_bits(text,100).tolist() if text else None
    model=network()
    x=x/np.abs(x).max()*.9
    result=dict(model="DeAR-v17",expected=expected,sample_rate=rate,checks=[])
    files=[]
    rows=[]
    def check(signal,label):
        info=extract_signal(model,signal,rate,device="cpu",batch_segs=1)
        bits=info["bits"]
        item=dict(condition=label,bits=bits,segments=info["segments"])
        if expected is not None:
            marks=[1 if a==b else -1 for a,b in zip(bits,expected,strict=True)]
            count=marks.count(1)
            item.update(matches=count,ber=(100-count)/100)
            rows.append((f"{label}    {count}/100",marks))
        else:
            rows.append((label,bits))
        result["checks"].append(item)
    if encode:
        y,_=embed_signal(model,x,rate,np.array(expected,dtype=np.int8),
                         strength=1.033,device="cpu",batch_segs=1)
        data,y=wav(y,rate)
        files.append(("audio","带水印 WAV","dear.wav",data))
        result["snr_db"]=snr(x,y)
        check(y,"WAV")
        if p["channel"]!="clean":
            if p["channel"]=="noise":
                noise=np.random.default_rng(54).normal(size=len(y))
                changed=y+noise*np.linalg.norm(y)/(10*np.linalg.norm(noise))
                condition="Noise 20 dB"
            else:
                lag=round(.05*rate)
                changed=(y+.3*np.pad(y[:-lag],(lag,0)))/1.3
                condition="Echo 50 ms"
            data,changed=wav(np.clip(changed,-1,1),rate)
            files.append(("audio","经数字信道处理的 WAV","channel.wav",data))
            check(changed,condition)
    else:
        check(x,"Uploaded WAV / FLAC")
    if expected is None:
        summary="100 decoded bits"
        message="已盲提取 100 位。未给参考文本，不计算准确率，输出比特不能证明存在水印。"
        legend="Blue = 1     Grey = 0     |     Direct decoding without a reference"
    else:
        summary="  /  ".join(f"{item['condition']}  {item['matches']}%" for item in result["checks"])
        message=f"直接提取与目标一致 {result['checks'][0]['matches']}/100 位。"
        if encode:
            message+=f"导出信噪比 {result['snr_db']} dB。"
        if len(rows)>1:
            message+=f"数字信道后仍一致 {result['checks'][1]['matches']}/100 位。"
        legend="Blue = match     Orange = mismatch     |     100 bits including 8 synchronization bits"
    files.append(("image","逐位读回结果","bits.png",graphic("A054   /   DeAR   /   v17",summary,rows,legend)))
    return message,files,result
