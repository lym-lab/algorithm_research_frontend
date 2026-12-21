"""POP surrogate: a frozen VITS posterior encoder + waveform decoder, plus the
sign-gradient perturbation loop from the official `protect.py` (POP/ESP modes).

`protect.py` optimises the mel reconstruction loss between the perturbed input
and the decoder output. For modes POP/ESP the gradient only flows through
``enc_q`` (spec -> z) and ``dec`` (z -> waveform); the text encoder, duration
predictor, alignment and flow are off that path, so only these two sub-modules
are instantiated here.

Two checkpoint layouts are auto-detected:

* official VITS release (``jaywalnut310/vits``, e.g. ``pretrained_ljs.pth``):
  ``enc_q.*`` / ``dec.*`` keys, single speaker (no ``gin_channels``
  conditioning, no ``emb_g``), ResBlock1, 512 initial channels,
  upsample rates [8, 8, 2, 2], kernels [16, 16, 4, 4], 22.05 kHz.
* Coqui VITS export: ``posterior_encoder.*`` / ``waveform_decoder.*`` with an
  ``emb_g`` speaker embedding and ``cond_layer`` naming, 256 channels,
  ResBlock2, upsample rates [8, 8, 4].
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vits.mel_processing import mel_spectrogram_torch, spectrogram_torch  # noqa: E402
from vits.models import Generator, PosteriorEncoder  # noqa: E402

SR = 22050
HOP = 256
WIN = 1024
NFFT = 1024
NMEL = 80
SEG_SAMPLES = 8192  # hps.train.segment_size in the official config
SEG_FRAMES = SEG_SAMPLES // HOP
C_MEL = 45.0
MODES = {"POP", "ESP"}

# Decoder geometry of the official LJSpeech checkpoint (ljs_base.json).
OFFICIAL_RATES = [8, 8, 2, 2]
OFFICIAL_KERNELS = [16, 16, 4, 4]
OFFICIAL_DILATIONS = [[1, 3, 5], [1, 3, 5], [1, 3, 5]]


def read_mono(path: Path, target_sr: int = SR) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    wav = data.mean(axis=1)
    if sr != target_sr:
        wav = AF.resample(torch.from_numpy(wav).unsqueeze(0), int(sr), target_sr).squeeze(0).numpy()
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def _indexed(src: Dict[str, torch.Tensor], prefix: str) -> List[int]:
    """Indices i for keys of the form f"{prefix}.{i}.*"."""
    found = set()
    for key in src:
        match = re.match(re.escape(prefix) + r"\.(\d+)\.", key)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


def _take(src: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    return {k[len(prefix) + 1:]: v for k, v in src.items() if k.startswith(prefix + ".")}


class PopSurrogate:
    """Frozen VITS sub-network used as the POP optimization target."""

    def __init__(self, weights_path: Path, device: torch.device, log=print):
        ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("model", ckpt)
        if not isinstance(sd, dict):
            raise RuntimeError(f"无法从 {weights_path} 解析出权重字典")

        if "enc_q.pre.weight" in sd:
            self.family = "vits-official"
            self.enc_q, self.dec, self.g = self._build_official(sd, log)
        elif "posterior_encoder.pre.weight" in sd:
            self.family = "vits-coqui"
            self.enc_q, self.dec, self.g = self._build_coqui(sd, log)
        else:
            raise RuntimeError(
                f"{weights_path} 不是可识别的 VITS 权重：缺少 enc_q.* / posterior_encoder.* 前缀"
            )

        self.checkpoint = str(weights_path)
        for module in (self.enc_q, self.dec):
            module.eval().to(device)
            for param in module.parameters():
                param.requires_grad_(False)
        self.device = device

    # ---- builders -------------------------------------------------------
    @staticmethod
    def _build_official(sd: Dict[str, torch.Tensor], log=print):
        if "enc_q.proj.weight" not in sd or "dec.conv_pre.weight" not in sd:
            raise RuntimeError("官方权重缺少 enc_q.proj / dec.conv_pre")

        spec_in = int(sd["enc_q.pre.weight"].shape[1])
        q_hidden = int(sd["enc_q.pre.weight"].shape[0])
        inter = int(sd["enc_q.proj.weight"].shape[0]) // 2
        q_layers = len(_indexed(sd, "enc_q.enc.in_layers"))
        n_up = len(_indexed(sd, "dec.ups"))
        kernels = [int(sd[f"dec.ups.{i}.weight_v"].shape[2]) for i in range(n_up)]
        ch = int(sd["dec.conv_pre.weight"].shape[0])

        if kernels != OFFICIAL_KERNELS:
            raise RuntimeError(f"官方解码器卷积核 {kernels} 与预期 {OFFICIAL_KERNELS} 不符")
        if n_up != len(OFFICIAL_RATES):
            raise RuntimeError(f"官方解码器上采样级数 {n_up} 与预期 {len(OFFICIAL_RATES)} 不符")

        resblock = "1" if "dec.resblocks.0.convs1.2.weight_v" in sd else "2"
        n_kernels = len(_indexed(sd, "dec.resblocks.0.convs1"))
        k_sizes = [int(sd[f"dec.resblocks.{j}.convs1.0.weight_v"].shape[2]) for j in range(n_kernels)]
        if resblock == "1":
            dilations = OFFICIAL_DILATIONS[:n_kernels]
        else:
            dilations = [[1, 2], [2, 6], [3, 12]][:n_kernels]

        enc_q = PosteriorEncoder(spec_in, inter, q_hidden, 5, 1, q_layers, gin_channels=0)
        dec = Generator(inter, resblock, k_sizes, dilations, OFFICIAL_RATES, ch, kernels,
                        gin_channels=0)
        try:
            enc_q.load_state_dict(_take(sd, "enc_q"), strict=True)
            dec.load_state_dict(_take(sd, "dec"), strict=True)
        except RuntimeError as exc:
            raise RuntimeError(f"官方 VITS 权重与推断结构不匹配：{exc}") from exc

        log(f"[pop] 官方 VITS 代理：{spec_in}->{q_hidden} posterior（{q_layers} 层），"
            f"decoder {ch}ch ResBlock{resblock} {k_sizes} × {n_up} 级上采样 {OFFICIAL_RATES}，"
            f"单说话人（无 gin 条件）")
        return enc_q, dec, None

    @staticmethod
    def _build_coqui(sd: Dict[str, torch.Tensor], log=print):
        enc_q = PosteriorEncoder(513, 192, 192, 5, 1, 16, gin_channels=256)
        dec = Generator(192, "2", [3, 5, 7], [[1, 2], [2, 6], [3, 12]],
                        [8, 8, 4], 256, [16, 16, 8], gin_channels=256)

        loaded = {}
        loaded["enc_q"] = PopSurrogate._load(enc_q, sd, "posterior_encoder")
        loaded["dec"] = PopSurrogate._load(
            dec, sd, "waveform_decoder",
            rename=lambda k: "cond" + k[len("cond_layer"):] if k.startswith("cond_layer") else k,
        )
        if min(loaded.values()) < 0.99:
            log(f"[pop] Coqui 权重仅部分加载：{loaded}")

        g = sd["emb_g.weight"][0].view(1, 256, 1)
        log("[pop] Coqui VITS 代理：256ch ResBlock2，speaker embedding 条件")
        return enc_q, dec, g

    @staticmethod
    def _load(module: torch.nn.Module, src: Dict[str, torch.Tensor], prefix: str,
              rename=None) -> float:
        target = module.state_dict()
        sub = _take(src, prefix)
        if rename is not None:
            sub = {rename(k): v for k, v in sub.items()}
        ok = {k: v for k, v in sub.items() if k in target and target[k].shape == v.shape}
        module.load_state_dict(ok, strict=False)
        return len(ok) / max(len(target), 1)

    # ---- inference ------------------------------------------------------
    def recon(self, wav: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (decoder output, matching reference slice) for a [1,1,T] waveform."""
        spec = spectrogram_torch(wav.squeeze(1), NFFT, SR, HOP, WIN, center=False)
        spec_len = torch.tensor([spec.size(2)], device=wav.device)
        z, _, _, _ = self.enc_q(spec, spec_len, g=self.g)
        if mode == "POP" and z.size(2) > SEG_FRAMES:
            z_slice = z[:, :, :SEG_FRAMES]
            ref_slice = wav[:, :, :SEG_SAMPLES]
        else:
            z_slice = z
            ref_slice = wav
        return self.dec(z_slice, g=self.g), ref_slice

    def mel_loss(self, wav: torch.Tensor, mode: str) -> Tuple[torch.Tensor, torch.Tensor]:
        out, ref = self.recon(wav, mode)
        a = mel_spectrogram_torch(ref.squeeze(1), NFFT, NMEL, SR, HOP, WIN, 0.0, None)
        b = mel_spectrogram_torch(out.squeeze(1), NFFT, NMEL, SR, HOP, WIN, 0.0, None)
        return F.l1_loss(a, b), out

    def perturb(self, wav_np: np.ndarray, mode: str, epsilon: float, steps: int,
                seed: int = 1234, progress=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run the official sign-gradient update (gradient descent on the mel loss)."""
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode}")
        torch.manual_seed(seed)

        wav = torch.from_numpy(wav_np).to(self.device).view(1, 1, -1)
        with torch.no_grad():
            clean_loss, _ = self.mel_loss(wav, mode)

        alpha = epsilon / 10.0
        p_wav = wav.clone()
        started = time.perf_counter()
        loss = clean_loss
        for i in range(steps):
            p_wav = p_wav.detach().requires_grad_(True)
            loss, _ = self.mel_loss(p_wav, mode)
            loss = loss * C_MEL
            loss.backward()
            with torch.no_grad():
                grad = p_wav.grad
                p_wav = (p_wav - alpha * torch.sign(grad)).clamp(
                    min=wav - epsilon, max=wav + epsilon).clamp(-1.0, 1.0)
            if progress is not None and ((i + 1) % 25 == 0 or i == 0):
                progress(i + 1, float(loss.detach()))

        with torch.no_grad():
            prot_loss, _ = self.mel_loss(p_wav, mode)

        prot = p_wav.squeeze().detach().cpu().numpy().astype(np.float32)
        diff = prot - wav_np
        snr = float(10.0 * np.log10(np.sum(wav_np.astype(np.float64) ** 2) /
                                    max(np.sum(diff.astype(np.float64) ** 2), 1e-12)))
        stats = {
            "mode": mode,
            "epsilon": epsilon,
            "steps": steps,
            "clean_mel_loss": round(float(clean_loss), 4),
            "protected_mel_loss": round(float(prot_loss), 4),
            "mel_loss_drop_pct": round(100.0 * (1.0 - float(prot_loss) / max(float(clean_loss), 1e-9)), 1),
            "linf": round(float(np.max(np.abs(diff))), 5),
            "snr_db": round(snr, 2),
            "elapsed_s": round(time.perf_counter() - started, 2),
        }
        return prot, stats


_CACHE: Dict[str, Any] = {}


def get_surrogate(weights_path: Path, device: torch.device, log=print) -> Optional[PopSurrogate]:
    key = str(Path(weights_path).resolve())
    cached = _CACHE.get(key)
    if cached is None:
        cached = PopSurrogate(Path(weights_path), device, log=log)
        _CACHE[key] = cached
    return cached
