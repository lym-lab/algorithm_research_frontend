"""Self-contained, cross-platform RW-VoiceShield inference, channel simulation,
FreeVC conversion, ECAPA-TDNN verification, and visualization engine."""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from torch.nn import functional as F

BASE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BASE_DIR / "vendor"
PARENT_ROOT = BASE_DIR.parent

# Optional local fallback paths when running inside the development workspace
for extra in (
    VENDOR_DIR,
    VENDOR_DIR / "FreeVC",
    PARENT_ROOT / "repro" / "train_deps",
    PARENT_ROOT / "demo_eval" / ".deps",
    PARENT_ROOT / "demo_eval" / ".pesq" / "Lib" / "site-packages",
):
    if extra.exists() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from nnAudio.features import MelSpectrogram
from model.waveunet import Waveunet
from models import SynthesizerTrn
from speaker_encoder import hparams
from speaker_encoder.voice_encoder import SpeakerEncoder
from wavlm import WavLM, WavLMConfig

try:
    from pesq import pesq as compute_pesq
except Exception:
    compute_pesq = None

try:
    from pystoi import stoi as compute_stoi
except Exception:
    compute_stoi = None

RATE = 16000
ASV_THRESHOLD = 0.328
NOISE_OUTPUT = "adv_noise"


def resolve_asset(rel_in_weights: str, dev_fallback: Optional[Path] = None) -> Path:
    """Look in ./weights/ first (GitHub / Huawei Cloud layout), then dev workspace."""
    primary = BASE_DIR / "weights" / rel_in_weights
    if primary.exists():
        return primary
    if dev_fallback is not None and dev_fallback.exists():
        return dev_fallback
    return primary


def read_audio_16k(source) -> np.ndarray:
    """Read audio from a file path or bytes buffer and resample to mono 16 kHz float32."""
    # Bound decoding at the source rate, even for highly compressed uploads.
    with sf.SoundFile(source) as f:
        sr = f.samplerate
        max_frames = int(sr * 15)
        wav = f.read(frames=max_frames, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != RATE:
        import math
        g = math.gcd(RATE, sr)
        wav = resample_poly(wav, RATE // g, sr // g).astype(np.float32)
    if not wav.size or not np.isfinite(wav).all():
        raise ValueError("音频为空或包含无效数值")
    return wav.astype(np.float32)


def encode_wav_bytes(wav: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(wav, -1.0, 1.0), RATE, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def apply_channel(waveform: np.ndarray, channel: str, seed: int = 2024) -> np.ndarray:
    x = np.asarray(waveform, dtype=np.float32)
    n = len(x)
    if channel == "clean":
        y = x.copy()
    elif channel == "mp3":
        buf = io.BytesIO()
        sf.write(buf, x, RATE, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.9)
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32")
    elif channel == "opus":
        buf = io.BytesIO()
        sf.write(buf, x, RATE, format="OGG", subtype="OPUS", compression_level=0.9)
        buf.seek(0)
        y, _ = sf.read(buf, dtype="float32")
    elif channel == "resample_8k":
        y = resample_poly(resample_poly(x, 1, 2), 2, 1).astype(np.float32)
    elif channel == "lowpass_3k4":
        sos = butter(4, 3400.0 / (RATE / 2.0), btype="low", output="sos")
        y = sosfiltfilt(sos, x).astype(np.float32)
    elif channel == "awgn_20db":
        rng = np.random.default_rng(seed)
        sig_pow = float(np.mean(x.astype(np.float64) ** 2))
        noise = rng.standard_normal(n).astype(np.float32)
        noise_pow = float(np.mean(noise.astype(np.float64) ** 2)) + 1e-12
        y = (x + np.sqrt(sig_pow / noise_pow) * (10.0 ** (-20.0 / 20.0)) * noise).astype(np.float32)
    elif channel == "spectral_gate":
        from scipy.signal import stft, istft
        _, _, Z = stft(x, fs=RATE, nperseg=512, noverlap=384)
        mag = np.abs(Z)
        noise_floor = np.percentile(mag, 25, axis=1, keepdims=True) * 1.8
        gain = np.clip((mag - noise_floor) / (mag + 1e-8), 0.15, 1.0)
        _, y = istft(Z * gain, fs=RATE, nperseg=512, noverlap=384)
        y = y.astype(np.float32)
    else:
        raise ValueError(f"Unsupported channel: {channel}")

    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, (0, n - len(y)))
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


class CheckpointSpeakerEncoder(SpeakerEncoder):
    def __init__(self, weights_path: Path, device: torch.device):
        torch.nn.Module.__init__(self)
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        state = ckpt["model_state"]
        hidden = state["lstm.weight_hh_l0"].shape[1]
        self.frontend = ckpt.get("frontend", "power")
        self.lstm = torch.nn.LSTM(40, hidden, 3, batch_first=True)
        self.linear = torch.nn.Linear(hidden, 256)
        self.relu = torch.nn.ReLU()
        self.load_state_dict({k: state[k] for k in self.state_dict()}, strict=True)
        self.device = device
        self.to(device).eval()

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        if self.frontend == "log":
            mels = F.layer_norm(mels.clamp_min(1e-5).log(), (40,))
        return super().forward(mels)


def build_waveunet() -> Waveunet:
    return Waveunet(
        1, [32, 64, 128, 256, 512, 1024], 1, [NOISE_OUTPUT],
        kernel_size=5, target_output_size=RATE, conv_type="gn", res="fixed", strides=4,
    )


def apply_noise(clean: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    noise = noise - noise.mean(dim=-1, keepdim=True)
    sig_pow = clean.square().mean(dim=-1, keepdim=True)
    noise_pow = noise.square().mean(dim=-1, keepdim=True)
    scale = (sig_pow / noise_pow.clamp_min(1e-12)).sqrt() * (10.0 ** (-snr_db / 20.0))
    return clean + scale * noise


def extract_chunk(waveform: np.ndarray, start: int, shapes: dict) -> np.ndarray:
    left = start - shapes["output_start_frame"]
    right = left + shapes["input_frames"]
    chunk = waveform[max(0, left):right]
    return np.pad(chunk, (max(0, -left), max(0, right - waveform.size)))


def compute_quality_metrics(clean: np.ndarray, shielded: np.ndarray) -> Dict[str, Optional[float]]:
    ref = clean.astype(np.float64)
    pert = shielded.astype(np.float64)
    err_pow = float(np.mean((pert - ref) ** 2)) + 1e-12
    snr_db = float(10.0 * np.log10((float(np.mean(ref ** 2)) + 1e-12) / err_pow))
    author_snr_db = float(abs(10.0 * np.log10((float(np.mean(pert ** 2)) + 1e-12) / err_pow)))
    pesq_val = float(compute_pesq(RATE, clean, shielded, "wb")) if compute_pesq else None
    estoi_val = float(compute_stoi(clean, shielded, RATE, extended=True)) if compute_stoi else None
    return {
        "snr_db": round(snr_db, 2),
        "author_snr_db": round(author_snr_db, 2),
        "pesq_wb": round(pesq_val, 3) if pesq_val is not None else None,
        "estoi": round(estoi_val, 3) if estoi_val is not None else None,
    }


def render_diagnostic_plot(clean: np.ndarray, shielded: np.ndarray, degraded: np.ndarray, channel: str) -> str:
    """Render waveform + perturbation spectrum comparison as base64 PNG."""
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "WenQuanYi Zen Hei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    t = np.arange(len(clean)) / RATE
    delta = shielded - clean
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.2), dpi=150, layout="constrained")

    axes[0].plot(t, clean, color="#0F2537", alpha=0.85, linewidth=0.7, label="原始语音 x")
    axes[0].plot(t, shielded, color="#1B7F79", alpha=0.55, linewidth=0.7, label="保护语音 x'")
    axes[0].set_title("时域波形对比 (几乎重合)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("时间 (s)", fontsize=8.5)
    axes[0].set_ylabel("幅值", fontsize=8.5)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, linestyle=":", alpha=0.5)

    axes[1].plot(t, delta, color="#D9534F", linewidth=0.65)
    axes[1].set_title("注入对抗扰动 δx = x' - x", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("时间 (s)", fontsize=8.5)
    axes[1].set_ylabel("扰动幅值", fontsize=8.5)
    axes[1].grid(True, linestyle=":", alpha=0.5)

    f1, p1 = welch(delta.astype(np.float64), fs=RATE, nperseg=min(1024, len(delta)))
    axes[2].semilogy(f1 / 1000.0, p1 + 1e-14, color="#1B7F79", linewidth=1.6, label="扰动 PSD (无损)")
    if channel != "clean":
        res = degraded - apply_channel(clean, channel)
        f2, p2 = welch(res.astype(np.float64), fs=RATE, nperseg=min(1024, len(res)))
        axes[2].semilogy(f2 / 1000.0, p2 + 1e-14, color="#D9534F", linestyle="--", linewidth=1.4, label=f"经 {channel} 后残余")
    axes[2].axvline(3.4, color="#64748B", linestyle=":", linewidth=1.1, label="3.4 kHz 语音频带边界")
    axes[2].set_title("对抗扰动功率谱密度 (PSD)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("频率 (kHz)", fontsize=8.5)
    axes[2].set_ylabel("PSD", fontsize=8.5)
    axes[2].legend(fontsize=7.5, loc="lower left")
    axes[2].grid(True, linestyle=":", alpha=0.5)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VoiceShieldService:
    """Lazy-loading, cached inference service for FastAPI and CLI."""

    MODEL_SPECS = {
        "pcs_w": {
            "name": "白盒 CS (P-CS-w)",
            "desc": "FreeVC 编码器 · 100k 步 · 高保真均衡防御",
            "ckpt": ("pcs_w_best.pt", PARENT_ROOT / "repro" / "paper_soxr_trim20" / "whitebox_cs_full_z20" / "best.pt"),
            "spk": ("pretrained_bak_5805000.pt", PARENT_ROOT / "repro" / "freevc" / "assets" / "pretrained_bak_5805000.pt"),
        },
        "pmse_w": {
            "name": "白盒 MSE (P-MSE-w)",
            "desc": "FreeVC 编码器 · 100k 步 · 强阻断 (93.3% ASR)",
            "ckpt": ("pmse_w_best.pt", PARENT_ROOT / "repro" / "paper_soxr_trim20" / "whitebox_mse_full_z20" / "best.pt"),
            "spk": ("pretrained_bak_5805000.pt", PARENT_ROOT / "repro" / "freevc" / "assets" / "pretrained_bak_5805000.pt"),
        },
        "pcs_b": {
            "name": "黑盒 CS (P-CS-b)",
            "desc": "VCTK 独立代理 · 30k 步 · 跨模型迁移 (100% PSR)",
            "ckpt": ("pcs_b_best.pt", PARENT_ROOT / "repro" / "paper_soxr_trim20" / "proxy_cs_full_z20" / "best.pt"),
            "spk": ("proxy_vctk_log_best.pt", PARENT_ROOT / "repro" / "proxy" / "vctk_512_log_soxr_trim20_cuda" / "best.pt"),
        },
        "eot_pcs_w": {
            "name": "改进信道鲁棒版 (EoT-VoiceShield)",
            "desc": "EoT 可微压缩/低通/加噪微调 · 抗 MP3/Opus/8kHz",
            "ckpt": ("eot_pcs_w_best.pt", PARENT_ROOT / "repro" / "robustness" / "eot_pcs_w" / "best.pt"),
            "spk": ("pretrained_bak_5805000.pt", PARENT_ROOT / "repro" / "freevc" / "assets" / "pretrained_bak_5805000.pt"),
        },
    }

    def __init__(self, device: Optional[str] = None):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.mel = MelSpectrogram(sr=RATE, n_fft=400, hop_length=160, n_mels=40, verbose=False).to(self.device)
        self._models: Dict[str, Waveunet] = {}
        self._spk_encoders: Dict[str, CheckpointSpeakerEncoder] = {}
        self._freevc = None
        self._ecapa = None

    def available_models(self):
        out = []
        for key, spec in self.MODEL_SPECS.items():
            ckpt = resolve_asset(*spec["ckpt"])
            spk = resolve_asset(*spec["spk"])
            out.append({
                "id": key,
                "name": spec["name"],
                "desc": spec["desc"],
                "ready": ckpt.is_file() and spk.is_file(),
            })
        return out

    def _get_waveunet_and_spk(self, model_id: str) -> Tuple[Waveunet, CheckpointSpeakerEncoder]:
        if model_id not in self.MODEL_SPECS:
            raise ValueError(f"Unknown model_id: {model_id}")
        spec = self.MODEL_SPECS[model_id]
        ckpt_path = resolve_asset(*spec["ckpt"])
        spk_path = resolve_asset(*spec["spk"])
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing Wave-U-Net checkpoint: {ckpt_path}")
        if not spk_path.is_file():
            raise FileNotFoundError(f"Missing speaker encoder weights: {spk_path}")

        if model_id not in self._models:
            m = build_waveunet().to(self.device).eval()
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            m.load_state_dict(state["model"], strict=True)
            self._models[model_id] = m

        spk_key = str(spk_path.resolve())
        if spk_key not in self._spk_encoders:
            self._spk_encoders[spk_key] = CheckpointSpeakerEncoder(spk_path, self.device)
        return self._models[model_id], self._spk_encoders[spk_key]

    @torch.inference_mode()
    def _encode_ref(self, encoder: CheckpointSpeakerEncoder, wav: np.ndarray) -> torch.Tensor:
        _, slices = encoder.compute_partial_slices(len(wav), 1.3, 0.75)
        end = slices[-1].stop
        padded = np.pad(wav, (0, max(0, end * 160 - len(wav))))
        mel = self.mel(torch.from_numpy(padded).unsqueeze(0).to(self.device)).transpose(1, 2)
        partials = torch.stack([mel[:, s] for s in slices], dim=1)
        encoded = encoder(partials.flatten(0, 1)).reshape(1, len(slices), -1)
        return F.normalize(encoded.mean(dim=1), dim=1)

    @torch.inference_mode()
    def protect(self, model_id: str, wav: np.ndarray, alt_wav: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
        model, spk_enc = self._get_waveunet_and_spk(model_id)
        prot_emb = self._encode_ref(spk_enc, wav)
        alt_emb = self._encode_ref(spk_enc, alt_wav)
        normalized = wav * (0.9 / max(float(np.max(np.abs(wav))), 1e-6))
        out_frames = model.shapes["output_frames"]
        parts = []
        for start in range(0, len(normalized), out_frames):
            chunk = extract_chunk(normalized, start, model.shapes)
            audio = torch.from_numpy(chunk).reshape(1, 1, -1).to(self.device)
            noise = model(audio, snr_db, prot_emb, alt_emb)[NOISE_OUTPUT][0, 0]
            clean = audio[0, 0, model.shapes["output_start_frame"]:model.shapes["output_end_frame"]]
            parts.append(apply_noise(clean, noise, snr_db).cpu().numpy())
        shielded = np.concatenate(parts)[:len(normalized)]
        peak = max(float(np.abs(shielded).max()), float(np.abs(normalized).max()), 1e-6)
        clean_out = (normalized / peak).astype(np.float32)
        shielded_out = (shielded / peak).astype(np.float32)
        return clean_out, shielded_out

    def _get_freevc(self):
        if self._freevc is None:
            wavlm_path = resolve_asset("WavLM-Large.pt", PARENT_ROOT / "repro" / "freevc" / "assets" / "WavLM-Large.pt")
            freevc_path = resolve_asset("freevc.pth", PARENT_ROOT / "repro" / "freevc" / "assets" / "freevc.pth")
            spk_path = resolve_asset("pretrained_bak_5805000.pt", PARENT_ROOT / "repro" / "freevc" / "assets" / "pretrained_bak_5805000.pt")
            cfg = json.loads((VENDOR_DIR / "FreeVC" / "configs" / "freevc.json").read_text(encoding="utf-8"))

            c_ckpt = torch.load(wavlm_path, map_location="cpu", weights_only=True)
            content_enc = WavLM(WavLMConfig(c_ckpt["cfg"])).eval()
            content_enc.load_state_dict(c_ckpt["model"], strict=True)
            content_enc.to(self.device)

            net_g = SynthesizerTrn(
                cfg["data"]["filter_length"] // 2 + 1,
                cfg["train"]["segment_size"] // cfg["data"]["hop_length"],
                **cfg["model"],
            ).eval()
            g_ckpt = torch.load(freevc_path, map_location="cpu", weights_only=True)
            net_g.load_state_dict(g_ckpt["model"], strict=True)
            net_g.to(self.device)

            spk_enc = CheckpointSpeakerEncoder(spk_path, self.device)
            self._freevc = (content_enc, net_g, spk_enc)
        return self._freevc

    def _get_ecapa(self):
        if self._ecapa is None:
            import torchaudio
            if not hasattr(torchaudio, "list_audio_backends"):
                torchaudio.list_audio_backends = lambda: ["soundfile"]
            from speechbrain.inference.speaker import EncoderClassifier
            from speechbrain.utils.fetching import LocalStrategy

            ecapa_dir = resolve_asset("ecapa_source", PARENT_ROOT / "demo_eval" / "cache" / "ecapa_source")
            self._ecapa = EncoderClassifier.from_hparams(
                source=ecapa_dir.as_posix(),
                overrides={"pretrained_path": ecapa_dir.as_posix()},
                local_strategy=LocalStrategy.NO_LINK,
                run_opts={"device": str(self.device)},
            )
        return self._ecapa

    @torch.inference_mode()
    def run_full_demo(
        self,
        model_id: str,
        protected_wav: np.ndarray,
        content_wav: np.ndarray,
        alternate_wav: np.ndarray,
        snr_db: float = 20.0,
        channel: str = "clean",
        run_vc: bool = True,
    ) -> dict:
        t0 = time.perf_counter()
        clean, shielded = self.protect(model_id, protected_wav, alternate_wav, snr_db)
        degraded = apply_channel(shielded, channel)

        quality = compute_quality_metrics(clean, shielded)
        ecapa = self._get_ecapa()

        def emb(x: np.ndarray) -> torch.Tensor:
            return ecapa.encode_batch(torch.from_numpy(x).unsqueeze(0).to(self.device)).flatten()

        e_ori = emb(clean)
        e_prot = emb(degraded)
        sim_prot = float(F.cosine_similarity(e_ori, e_prot, dim=0))

        before_wav = None
        after_wav = None
        sim_before = None
        sim_after = None
        if run_vc:
            content_enc, net_g, spk_enc = self._get_freevc()
            c_in = torch.from_numpy(content_wav).unsqueeze(0).to(self.device)
            feats = content_enc.extract_features(c_in)[0].transpose(1, 2)

            torch.manual_seed(2024)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(2024)
            g_clean = self._encode_ref(spk_enc, clean)
            before_wav = net_g.infer(feats, g=g_clean)[0, 0].float().cpu().numpy()

            torch.manual_seed(2024)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(2024)
            g_deg = self._encode_ref(spk_enc, degraded)
            after_wav = net_g.infer(feats, g=g_deg)[0, 0].float().cpu().numpy()

            sim_before = float(F.cosine_similarity(e_ori, emb(before_wav), dim=0))
            sim_after = float(F.cosine_similarity(e_ori, emb(after_wav), dim=0))

        plot_b64 = render_diagnostic_plot(clean, shielded, degraded, channel)

        def to_b64_wav(w: Optional[np.ndarray]) -> Optional[str]:
            if w is None:
                return None
            return base64.b64encode(encode_wav_bytes(w)).decode("ascii")

        return {
            "model_id": model_id,
            "channel": channel,
            "snr_target_db": snr_db,
            "device": str(self.device),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "asv_threshold": ASV_THRESHOLD,
            "metrics": {
                **quality,
                "similarity_protected": round(sim_prot, 4),
                "speaker_preserved": sim_prot >= ASV_THRESHOLD,
                "similarity_before": round(sim_before, 4) if sim_before is not None else None,
                "similarity_after": round(sim_after, 4) if sim_after is not None else None,
                "eligible": (sim_before >= ASV_THRESHOLD) if sim_before is not None else None,
                "attack_success": (sim_after < ASV_THRESHOLD) if sim_after is not None else None,
            },
            "plot_png_base64": plot_b64,
            "audio_wav_base64": {
                "ori_input": to_b64_wav(clean),
                "adv_input": to_b64_wav(degraded),
                "before": to_b64_wav(before_wav),
                "after": to_b64_wav(after_wav),
            },
        }
