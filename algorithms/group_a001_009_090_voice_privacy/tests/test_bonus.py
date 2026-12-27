"""加分项（BX-0 ~ BX-7）全套模块单元测试（纯 CPU、无大权重依赖、秒级完成）。"""
from __future__ import annotations

import os
import sys
import types

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.core import attacks as atk  # noqa: E402
from src.core.config import Config  # noqa: E402
from src.core.io import Audio  # noqa: E402
from src.plugins.a009.adapter import A009Adapter  # noqa: E402
from src.plugins.a009.paper_align import (  # noqa: E402
    PLUS_MODES,
    add_noise_paper,
    add_noise_paper_plus,
    differentiable_channel_eot,
    formant_band_mask,
    speech_envelope_gate,
)
from tools.a090_asr_shim import get_cs_enhance_prompt  # noqa: E402
from tools.a090_csp_analysis import (  # noqa: E402
    compute_csp,
    compute_oracle_breakdown,
    extract_en_tokens,
    mixed_error_rate,
    summarize_cs_records,
)
from tools.band_analysis import band_energy, get_bands, silence_exposure_analysis  # noqa: E402


def _make_speech_with_silence(sr: int = 16000, dur: float = 2.0) -> np.ndarray:
    """构造含首尾静音段（各 0.4s）与中间共振峰谐波有声段（1.2s）的合成测试信号。"""
    n = int(sr * dur)
    t = np.arange(n, dtype=np.float32) / sr
    wav = np.zeros(n, dtype=np.float32)
    s0, s1 = int(0.4 * sr), int(1.6 * sr)
    speech = (
        0.35 * np.sin(2 * np.pi * 220 * t[s0:s1])
        + 0.25 * np.sin(2 * np.pi * 660 * t[s0:s1])
        + 0.15 * np.sin(2 * np.pi * 1500 * t[s0:s1])
    )
    wav[s0:s1] = speech.astype(np.float32)
    return wav


def _dummy_enkidu(sr: int = 16000, frame_length: int = 120):
    return types.SimpleNamespace(
        device="cpu",
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        window=torch.hann_window(1024),
        noise_level=0.4,
        frame_length=frame_length,
        sample_rate=sr,
    )


# --------------------------- BX-0: attacks.py ---------------------------
def test_bx0_registry_contains_opus_ladder_and_sg_denoise():
    for key in ("opus_64", "opus_32", "opus_24", "opus_16", "opus_8", "sg_denoise"):
        assert key in atk.REGISTRY


def test_bx0_sg_denoise_suppresses_stationary_noise():
    sr = 16000
    clean = _make_speech_with_silence(sr=sr, dur=2.0)
    rng = np.random.default_rng(42)
    noise = (0.04 * rng.standard_normal(len(clean))).astype(np.float32)
    noisy = np.clip(clean + noise, -1.0, 1.0).astype(np.float32)

    out = atk.apply_attack(Audio(wav=noisy, sr=sr), "sg_denoise")
    assert out.sr == sr and len(out.wav) == len(noisy)
    assert np.all(np.isfinite(out.wav))
    # 首段静音中的平稳白噪能量应显著下降（Rayleigh 尾阈下至少降 >5 dB，同时有声段保留 >80% 能量）
    sil_before = float(np.mean(noisy[: int(0.35 * sr)] ** 2))
    sil_after = float(np.mean(out.wav[: int(0.35 * sr)] ** 2))
    sp_before = float(np.mean(noisy[int(0.5 * sr) : int(1.5 * sr)] ** 2))
    sp_after = float(np.mean(out.wav[int(0.5 * sr) : int(1.5 * sr)] ** 2))
    assert sil_after < sil_before * 0.30
    assert sp_after > sp_before * 0.80


def test_bx0_sg_denoise_handles_zero_and_short_audio():
    z = Audio(wav=np.zeros(1600, dtype=np.float32), sr=16000)
    out = atk.sg_denoise(z)
    assert len(out.wav) == 1600 and float(np.max(np.abs(out.wav))) == 0.0


# --------------------------- BX-6: Enkidu-Plus ---------------------------
def test_bx6_formant_band_mask_cutoff_and_taper():
    m = formant_band_mask(n_fft=1024, sr=16000)
    assert m.shape == (1, 513, 1)
    freqs = torch.fft.rfftfreq(1024, d=1.0 / 16000)
    # 阻带严格为 0（<200 Hz 与 >3900 Hz）
    assert float(m[0, freqs < 200.0, 0].max()) == 0.0
    assert float(m[0, freqs > 3900.0, 0].max()) == 0.0
    # 核心共振峰通带严格为 1（300-3600 Hz）
    pass_sel = (freqs >= 300.0) & (freqs <= 3600.0)
    assert torch.allclose(m[0, pass_sel, 0], torch.ones(int(pass_sel.sum())))


def test_bx6_energy_gate_suppresses_silence_exposure_over_15db():
    sr = 16000
    clean = _make_speech_with_silence(sr=sr, dur=2.0)
    enk = _dummy_enkidu(sr=sr)
    torch.manual_seed(0)
    d_r = torch.randn((1, 513, 120)) * 0.3
    d_i = torch.randn((1, 513, 120)) * 0.3
    x = torch.from_numpy(clean).reshape(1, -1)

    y_base = add_noise_paper(enk, x, d_r, d_i, random_offset=False).numpy().reshape(-1)
    y_plus = add_noise_paper_plus(
        enk, x, d_r, d_i, random_offset=False, use_band_mask=True, use_energy_gate=True
    ).numpy().reshape(-1)

    sil_base = silence_exposure_analysis(clean, y_base, sr=sr)
    sil_plus = silence_exposure_analysis(clean, y_plus, sr=sr)
    # 门控后静音帧泄露功率较原版下降应远超 15 dB
    drop_db = sil_base["silence_delta_power_db"] - sil_plus["silence_delta_power_db"]
    assert drop_db > 15.0
    # 频带掩码使 >4 kHz 能量接近零
    e_plus = band_energy(y_plus - clean, sr=sr, bands=get_bands(16000))
    hi_ratio = float(e_plus[5:].sum() / (e_plus.sum() + 1e-20))
    assert hi_ratio < 0.02


@pytest.mark.parametrize("choice", [0, 1, 2, 3, 4])
def test_bx6_differentiable_eot_preserves_shape_and_grad(choice):
    wav = torch.from_numpy(_make_speech_with_silence(sr=16000, dur=1.0)).reshape(1, -1)
    delta = torch.zeros_like(wav, requires_grad=True)
    y = (wav + 0.05 * delta).clamp(-1.0, 1.0)
    out = differentiable_channel_eot(y, sr=16000, choice=choice)
    assert out.shape == y.shape
    loss = out.pow(2).mean()
    loss.backward()
    assert delta.grad is not None and torch.isfinite(delta.grad).all()
    assert float(delta.grad.abs().sum()) > 0.0


def test_bx6_adapter_ufp_name_isolates_all_ablation_modes():
    names = set()
    for mode in ("upstream", *PLUS_MODES.keys()):
        cfg = Config(enkidu_align=mode, enkidu_ufp_tag="deadbeef")
        ad = A009Adapter(cfg)
        names.add(ad._ufp_name())
    assert len(names) == 5


def test_bx6_speech_envelope_gate_zero_audio_no_nan():
    stft_zero = torch.zeros((1, 513, 30), dtype=torch.complex64)
    g = speech_envelope_gate(stft_zero)
    assert torch.isfinite(g).all()
    assert torch.allclose(g, torch.full_like(g, 0.03))


# --------------------------- BX-4: band_analysis ---------------------------
def test_bx4_adaptive_bands_16k_and_24k():
    b16 = get_bands(16000)
    b24 = get_bands(24000)
    assert len(b16) == 8 and b16[-1][1] == 8000
    assert (3000, 4000) in b16 and (5000, 6400) in b16
    assert len(b24) == 8 and b24[-1][1] == 12000


# --------------------------- BX-3C / BX-5 / BX-7: CSP & Prompt ---------------------------
def test_bx7_cs_enhance_prompt_switch(monkeypatch):
    monkeypatch.setenv("A090_CS_ENHANCE", "0")
    assert get_cs_enhance_prompt(None) is None
    monkeypatch.setenv("A090_CS_ENHANCE", "1")
    p = get_cs_enhance_prompt(None)
    assert p is not None and "GPU" in p and "baseline" in p
    # 单语模式下不应误触发混说提示词
    assert get_cs_enhance_prompt("en") is None


def test_bx3c_csp_and_oracle_breakdown():
    s = "今天我们用 V100 跑完 baseline，记得 check 一下 GPU memory。"
    assert compute_csp(s) == 7
    assert extract_en_tokens(s) == ["v100", "baseline", "check", "gpu", "memory"]
    assert compute_csp("今天天气真不错") == 0
    assert compute_csp("Hello world from LibriSpeech") == 0
    assert mixed_error_rate(s, s) == 0.0

    std_recs = [
        {"gold": "今天 check GPU baseline", "asr": "今天检查显卡基线", "anon_asr": "今天检查显卡基线", "secs": 0.12},
        {"gold": "我们用 V100 跑模型", "asr": "我们用 V100 跑模型", "anon_asr": "我们用模型", "secs": 0.10},
    ]
    ora_recs = [
        {"gold": "今天 check GPU baseline", "asr": "今天 check GPU baseline", "anon_asr": "今天 check GPU baseline", "secs": 0.11},
        {"gold": "我们用 V100 跑模型", "asr": "我们用 V100 跑模型", "anon_asr": "我们用 V100 跑模型", "secs": 0.09},
    ]
    std_s = summarize_cs_records(std_recs)
    ora_s = summarize_cs_records(ora_recs)
    assert std_s["csp_zero_rate"] == 1.0
    assert ora_s["csp_retention"] == 1.0
    bd = compute_oracle_breakdown(std_s, ora_s)
    assert bd["frontend_asr_share"] == 1.0
