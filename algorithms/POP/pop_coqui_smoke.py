"""Smoke test: POP perturbation on the coqui VITS surrogate (posterior+flow+decoder)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF
from pesq import pesq
from pystoi import stoi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from vits.models import Generator, PosteriorEncoder, ResidualCouplingBlock  # noqa: E402
from vits.mel_processing import mel_spectrogram_torch, spectrogram_torch  # noqa: E402

SR = 22050
HOP = 256
WIN = 1024
NFFT = 1024
NMEL = 80
SEG = 8192  # samples
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_surrogate():
    ck = torch.load(ROOT / ".weights" / "neon_vits_ljs.pth.tar", map_location="cpu", weights_only=False)
    sd = ck["model"]
    enc_q = PosteriorEncoder(513, 192, 192, 5, 1, 16, gin_channels=256)
    flow = ResidualCouplingBlock(192, 192, 5, 1, 4, n_flows=2, gin_channels=256)
    dec = Generator(192, "2", [3, 5, 7], [[1, 2], [2, 6], [3, 12]], [8, 8, 4], 256, [16, 16, 8], gin_channels=256)

    def load(mod, prefix, rename=None):
        target = mod.state_dict()
        src = {k[len(prefix) + 1:]: v for k, v in sd.items() if k.startswith(prefix + ".")}
        if rename:
            src = {rename(k): v for k, v in src.items()}
        ok = {k: v for k, v in src.items() if k in target and target[k].shape == v.shape}
        missing = [k for k in target if k not in ok]
        print(f"[load] {prefix}: {len(ok)}/{len(target)} loaded, missing {len(missing)}")
        if missing:
            print("  ", missing[:6])
        mod.load_state_dict(ok, strict=False)

    load(enc_q, "posterior_encoder")
    load(flow, "flow")
    load(dec, "waveform_decoder", rename=lambda k: "cond" + k[len("cond_layer"):] if k.startswith("cond_layer") else k)
    g = sd["emb_g.weight"][0].view(1, 256, 1)  # [1, 256, 1]
    enc_q.eval().to(DEVICE)
    flow.eval().to(DEVICE)
    dec.eval().to(DEVICE)
    for p in list(enc_q.parameters()) + list(flow.parameters()) + list(dec.parameters()):
        p.requires_grad_(False)
    return enc_q, flow, dec, g.to(DEVICE)


def read_audio(path: Path) -> torch.Tensor:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = torch.from_numpy(data.mean(axis=1))
    if sr != SR:
        wav = AF.resample(wav.unsqueeze(0), sr, SR).squeeze(0)
    return wav.clamp(-1, 1).to(DEVICE).unsqueeze(0).unsqueeze(0)  # [1,1,T]


def mel_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ma = mel_spectrogram_torch(a.squeeze(1), NFFT, NMEL, SR, HOP, WIN, 0.0, None)
    mb = mel_spectrogram_torch(b.squeeze(1), NFFT, NMEL, SR, HOP, WIN, 0.0, None)
    return F.l1_loss(ma, mb)


def surrogate_recon(enc_q, flow, dec, g, wav: torch.Tensor, mode: str):
    spec = spectrogram_torch(wav.squeeze(1), NFFT, SR, HOP, WIN, center=False)
    z, _, _, _ = enc_q(spec, torch.tensor([spec.size(2)], device=wav.device), g=g)
    if mode == "POP":
        z_slice = z[:, :, : SEG // HOP]
        wav_slice = wav[:, :, :SEG]
    else:
        z_slice = z
        wav_slice = wav
    out = dec(z_slice, g=g)
    return out, wav_slice


def protect(path: Path, mode: str = "ESP", iters: int = 200, eps: float = 8 / 255):
    enc_q, flow, dec, g = load_surrogate()
    wav = read_audio(path)
    with torch.no_grad():
        clean_out, clean_slice = surrogate_recon(enc_q, flow, dec, g, wav, mode)
        clean_loss = mel_loss(clean_slice, clean_out).item()

    alpha = eps / 10
    p_wav = wav.clone()
    start = time.time()
    for i in range(iters):
        p_wav = p_wav.detach().requires_grad_(True)
        out, wav_slice = surrogate_recon(enc_q, flow, dec, g, p_wav, mode)
        loss = mel_loss(wav_slice, out) * 45.0
        loss.backward()
        with torch.no_grad():
            grad = p_wav.grad
            p_wav = (p_wav - alpha * torch.sign(grad)).clamp(min=wav - eps, max=wav + eps).clamp(-1, 1)
        if (i + 1) % 25 == 0 or i == 0:
            print(f"  iter {i+1:3d} loss {loss.item():.4f} L_inf {(p_wav - wav).abs().max().item():.5f}")
    elapsed = time.time() - start

    with torch.no_grad():
        prot_out, prot_slice = surrogate_recon(enc_q, flow, dec, g, p_wav, mode)
        prot_loss = mel_loss(prot_slice, prot_out).item()

    ref = wav.squeeze().cpu().numpy()
    prot = p_wav.squeeze().detach().cpu().numpy()
    ref16 = AF.resample(torch.from_numpy(ref).unsqueeze(0), SR, 16000).squeeze(0).numpy()
    prot16 = AF.resample(torch.from_numpy(prot).unsqueeze(0), SR, 16000).squeeze(0).numpy()
    n = min(len(ref16), len(prot16))
    p = pesq(16000, ref16[:n], prot16[:n], "wb")
    s = stoi(ref16[:n], prot16[:n], 16000)
    snr = 10 * np.log10(np.sum(ref ** 2) / max(np.sum((prot - ref) ** 2), 1e-12))
    linf = float(np.max(np.abs(prot - ref)))

    outdir = ROOT / ".weights" / "pop_smoke"
    outdir.mkdir(parents=True, exist_ok=True)
    sf.write(outdir / f"protected_{mode}.wav", prot, SR)
    print(
        f"mode={mode} iters={iters} eps={eps:.4f} elapsed={elapsed:.1f}s\n"
        f"  mel_loss clean={clean_loss:.4f} protected={prot_loss:.4f} ratio={prot_loss/max(clean_loss,1e-9):.2f}x\n"
        f"  PESQ={p:.3f} STOI={s:.4f} SNR={snr:.2f}dB Linf={linf:.5f}"
    )


if __name__ == "__main__":
    src = ROOT / "Mel_Shield/Mel_shield1.0/MelShield/outputs/example/baseline.wav"
    mode = sys.argv[1] if len(sys.argv) > 1 else "ESP"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    protect(src, mode=mode, iters=iters)