import numpy as np
import torch
import torchaudio.functional as AF
import soundfile as sf
from pystoi import stoi
from pesq import pesq
from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score
import inspect


def _read_wav_mono(path: str):

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    return x, int(sr)


def _resample_np(x: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    if sr == target_sr:
        return x
    xt = torch.from_numpy(x).unsqueeze(0)
    yt = AF.resample(xt, sr, target_sr).squeeze(0)
    return yt.detach().cpu().numpy().astype(np.float32)


def _match_len(a: np.ndarray, b: np.ndarray):
    L = min(len(a), len(b))
    return a[:L], b[:L]


def _dnsmos(deg_1xt: torch.Tensor, sr: int, personalized: bool = False) -> float:

    sig = inspect.signature(deep_noise_suppression_mean_opinion_score)
    params = sig.parameters
    kwargs = {}


    if "sample_rate" in params:
        kwargs["sample_rate"] = sr
    elif "fs" in params:
        kwargs["fs"] = sr
    elif "sampling_rate" in params:
        kwargs["sampling_rate"] = sr


    if "personalized" in params:
        p = params["personalized"]
        if p.kind == inspect.Parameter.POSITIONAL_ONLY:
            out = deep_noise_suppression_mean_opinion_score(deg_1xt, personalized, **kwargs)
        else:
            kwargs["personalized"] = personalized
            out = deep_noise_suppression_mean_opinion_score(deg_1xt, **kwargs)
    else:
        out = deep_noise_suppression_mean_opinion_score(deg_1xt, **kwargs)

    return float(out.mean().item())


def compute_metrics(ref_path: str, deg_path: str, dnsmos_personalized: bool = False):

    ref, ref_sr = _read_wav_mono(ref_path)
    deg, deg_sr = _read_wav_mono(deg_path)


    if deg_sr != ref_sr:
        deg = _resample_np(deg, deg_sr, ref_sr)
        deg_sr = ref_sr

    ref, deg = _match_len(ref, deg)

    stoi_score = float(stoi(ref, deg, ref_sr, extended=False))

    ref16 = _resample_np(ref, ref_sr, 16000)
    deg16 = _resample_np(deg, ref_sr, 16000)
    ref16, deg16 = _match_len(ref16, deg16)

    pesq_score = float(pesq(16000, ref16, deg16, mode="wb"))

    deg16_t = torch.from_numpy(deg16).unsqueeze(0)
    dnsmos_score = _dnsmos(deg16_t, sr=16000, personalized=dnsmos_personalized)

    return {"PESQ": pesq_score, "STOI": stoi_score, "DNSMOS": dnsmos_score}
