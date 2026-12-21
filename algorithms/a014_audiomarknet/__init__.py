"""Original AudioMarkNet inference and our closed-set extension."""
import ast
import types
from functools import lru_cache

import numpy as np
from scipy.signal import resample_poly
import torch

from audio_io import checked, graphic, snr, wav
from .fusion import Fusion, SR

CODES=["p261","p225","p294","p347","p238","p234","p248","p335","p245","p326","p302"]


def definitions(source,names,**context):
    """Load only needed definitions from hash-pinned upstream files."""
    path=checked(source)
    tree=ast.parse(path.read_text("utf-8-sig"),filename=str(path))
    tree.body=[s for s in tree.body if isinstance(s,(ast.ClassDef,ast.FunctionDef)) and s.name in names]
    ns=dict(torch=torch,np=np,nn=torch.nn,F=torch.nn.functional,**context)
    exec(compile(tree,str(path),"exec"),ns)
    return types.SimpleNamespace(**{k:ns[k] for k in names})


@lru_cache(None)
def release():
    import torchaudio
    bundle=torchaudio.pipelines.WAV2VEC2_LARGE
    # The complete release checkpoint already includes the speech model.
    def architecture(**kwargs):
        return torchaudio.models.wav2vec2_model(**bundle._params)
    pipelines=types.SimpleNamespace(WAV2VEC2_LARGE=types.SimpleNamespace(
        sample_rate=bundle.sample_rate,get_model=architecture))
    device=torch.device("cpu")
    utils=definitions("my_utils/utils.py",["cal_spec","inv_spec"],device=device)
    utils.device=device
    network=definitions("models/WatermarkNet.py",["relu_encoder","relu_decoder",
        "WatermarkDecoder","MyWatermarkEncoder","WatermarkNet"],pipelines=pipelines,utils=utils)
    speakers,_,benign=definitions("exp_setup.py",["get_speakers_and_wm"]).get_speakers_and_wm(None,16)
    if [s["speaker"].split("_")[-1] for s in speakers]!=CODES:
        raise RuntimeError("注册码顺序不一致")
    net=network.WatermarkNet(benign,SR,SR,".",aug_normal_prob=.4,aug_normal_scale=.04)
    net.MIN_SPEECH_SPEC_POWER=0
    state=torch.load(checked("release-169.pt"),weights_only=True,map_location="cpu",mmap=True)
    net.load_state_dict(state["model_state"],strict=True)
    pool=torch.from_numpy(np.stack([s["org_wm"] for s in speakers]))
    return net.eval(),pool,speakers


@lru_cache(None)
def fusion():
    state=torch.load(checked("fusion.pt"),weights_only=True,map_location="cpu")
    return Fusion(state).eval(),state["codes"][:11],None


@torch.inference_mode()
def process(x,rate,p):
    j=CODES.index(p["code"])
    encode=p["operation"]=="embed"
    if rate!=SR:
        x=resample_poly(x,SR,rate).astype(np.float32)
    x=np.clip(x,-1,1)
    files,rows,stats,messages=[],[],[],[]
    for name in (["release","quiet"] if p["model"]=="compare" else [p["model"]]):
        net,pool,speakers=release() if name=="release" else fusion()
        title = {
            "release": "作者模型",
            "quiet": "音质优先的融合模型",
            "strong": "抗噪优先的融合模型",
        }[name]
        def read_codes(signal):
            return [CODES[i] if 0<=i<len(CODES) else None for i in net.inference(signal,pool,False).tolist()]
        before=read_codes(x)
        item=dict(model=name,source_codes=before)
        if encode:
            if name=="release":
                _,_,y=net.test_wm_capability(x,speakers[j]["encoded_wm"])
                y=y.flatten()[:len(x)].cpu().numpy()
            else:
                y=net.encode_file(x,j,strong=name=="strong")
            data,y=wav(y,SR,"FLOAT")
            files.append(("audio",title + "的水印音频",name+".wav",data))
            item["snr_db"]=snr(x,y)
            ids=read_codes(y)
        else:
            ids=before
        marks=[0 if c is None else (1 if c==p["code"] else -1) for c in ids]
        item.update(decoded=ids,target_hits=marks.count(1),other=marks.count(-1),missing=marks.count(0))
        label={"release":"AudioMarkNet 169","quiet":"Fusion 39 dB","strong":"Fusion 36 dB"}[name]
        rows.append((f"{label}     {marks.count(1)}/{len(ids)}",marks))
        messages.append(f"{title} 命中 {marks.count(1)}/{len(ids)} 段，错码 {marks.count(-1)} 段"+
                        (f"，SNR {item['snr_db']} dB" if encode else "")+"。")
        stats.append(item)
    files.append(("image","逐秒水印归属","segments.png",graphic("A014   /   Registered watermark",
        f"Target {p['code']}    /    {len(x)/SR:.2f} s",rows,
        "One cell per second     |     Blue = target     Orange = other code     Grey = no match")))
    return "".join(messages),files,dict(sample_rate=SR,results=stats,target=p["code"])
