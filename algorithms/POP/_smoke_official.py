import sys, time, json
from pathlib import Path

sys.path.insert(0, r"D:/语音识别与合成/POP")

import numpy as np
import torch
import torchaudio.functional as AF
from pesq import pesq
from pystoi import stoi

from pop_surrogate import PopSurrogate, read_mono, SR

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WAV = Path(r"D:/语音识别与合成/.weights/fork/test_dataset/ori/PA_D_0000028_PA_E_0113356.wav")
OFFICIAL = Path(r"D:/语音识别与合成/POP/checkpoints/pretrained_ljs.pth")
COQUI = Path(r"D:/语音识别与合成/.weights/neon_vits_ljs.pth.tar")


def quality(ref, prot):
    a16 = AF.resample(torch.from_numpy(ref), SR, 16000).numpy()
    b16 = AF.resample(torch.from_numpy(prot), SR, 16000).numpy()
    return round(float(pesq(16000, a16, b16, "wb")), 3), round(float(stoi(a16, b16, 16000)), 4)


wav = read_mono(WAV)
print("device", DEV, "wav", WAV.name, "dur", round(len(wav) / SR, 2), flush=True)

t0 = time.perf_counter()
sur = PopSurrogate(OFFICIAL, DEV)
print("official loaded", sur.family, round(time.perf_counter() - t0, 2), "s", flush=True)

with torch.no_grad():
    t = torch.from_numpy(wav).to(DEV).view(1, 1, -1)
    loss, out = sur.mel_loss(t, "POP")
print("clean mel loss", float(loss), "dec out", tuple(out.shape), flush=True)

t0 = time.perf_counter()
prot, stats = sur.perturb(wav, "POP", 0.031, 20)
print("20-step stats", json.dumps(stats), flush=True)
print("pesq/stoi", quality(wav, prot), flush=True)

t0 = time.perf_counter()
prot, stats = sur.perturb(wav, "POP", 0.031, 200)
print("200-step elapsed", round(time.perf_counter() - t0, 1), flush=True)
print("200-step stats", json.dumps(stats), flush=True)
print("pesq/stoi", quality(wav, prot), flush=True)

# verify on the protected clip
with torch.no_grad():
    vloss, _ = sur.mel_loss(torch.from_numpy(prot).to(DEV).view(1, 1, -1), "POP")
print("verify loss", float(vloss), flush=True)

if COQUI.is_file():
    try:
        cq = PopSurrogate(COQUI, DEV)
        print("coqui loaded", cq.family, flush=True)
    except Exception as exc:
        print("coqui FAILED", type(exc).__name__, exc, flush=True)
else:
    print("coqui weights absent", COQUI, flush=True)
