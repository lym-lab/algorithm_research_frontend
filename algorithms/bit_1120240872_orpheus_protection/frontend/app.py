"""ORPHEUS 演示前端（Gradio）。

功能：上传混音片段 → 注入抗源分离与抗转码扰动 → 试听对比 + 波形/语谱可视化 + 量化指标。
支持两种启动模式：
  - 完整推理模式（需 GPU/权重）：python frontend/app.py --port 7860
  - 预计算演示模式（无 GPU 可秒级启动）：python frontend/app.py --demo-mode --port 7860
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy import signal as sig  # noqa: E402

SR = 44100
MAX_SEC = 12
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

state = {"sur": None, "umx": None, "encs": None, "dev": None}


def _find_ref() -> Path:
    for p in [
        ROOT / "assets" / "farref_voc.wav",
        ROOT / "experiments" / "baseline" / "clips" / "farref_voc.wav",
    ]:
        if p.is_file():
            return p
    raise FileNotFoundError("未找到默认参考音频 assets/farref_voc.wav")


def ensure_models(use_umx: bool = False):
    if state["sur"] is None:
        from scripts.run_protect_smoke import GradEncoder
        from src.encoders import TorchaudioSSLEncoder
        from src.metrics import SISMetric
        from src.surrogates import BSRNNSurrogate

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sis = SISMetric(backend="resnetse", device=dev)
        encs = [GradEncoder(sis), TorchaudioSSLEncoder("hubert_base", device=dev)]
        if dev == "cuda":
            from src.encoders.whisper_enc import WhisperContentEncoder
            encs.append(WhisperContentEncoder(device=dev))
        state["sur"] = BSRNNSurrogate(device=dev)
        state["encs"] = encs
        state["dev"] = dev
    sur2 = None
    if use_umx:
        if state["umx"] is None:
            from src.surrogates.umx_wrapper import UMXSurrogate
            state["umx"] = UMXSurrogate(device=state["dev"])
        sur2 = state["umx"]
    return state["sur"], sur2, state["encs"], state["dev"]


def _load_mono_44k(path: Path) -> np.ndarray:
    import torchaudio.functional as AF
    w, s = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if s != SR:
        w = AF.resample(torch.from_numpy(w).unsqueeze(0), s, SR).squeeze(0).numpy()
    return w[: MAX_SEC * SR]


def make_comparison_figure(x: np.ndarray, x_adv: np.ndarray):
    n = min(len(x), len(x_adv))
    x, x_adv = x[:n], x_adv[:n]
    delta = x_adv - x
    t_axis = np.arange(n) / SR

    fig, axes = plt.subplots(2, 3, figsize=(12, 5.2), dpi=130)
    panels = [
        (x, "Original Mix x", "#23306B"),
        (x_adv, "Protected Mix x_adv", "#0D9488"),
        (delta * 50, "Perturbation delta (x50)", "#E8590C"),
    ]
    for col, (wav, title, color) in enumerate(panels):
        axes[0, col].plot(t_axis, wav, lw=0.35, color=color)
        axes[0, col].set_title(f"{title} - Waveform", fontsize=10, fontweight="bold")
        axes[0, col].set_xlabel("Time (s)", fontsize=8)
        axes[0, col].set_ylim(-1.05, 1.05)
        axes[0, col].grid(alpha=0.2)

        f, tt, S = sig.spectrogram(wav, SR, nperseg=1024, noverlap=768)
        axes[1, col].pcolormesh(tt, f / 1000.0, 10 * np.log10(S + 1e-10), shading="auto", cmap="magma")
        axes[1, col].set_title(f"{title} - Spectrogram", fontsize=10)
        axes[1, col].set_xlabel("Time (s)", fontsize=8)
        axes[1, col].set_ylabel("Freq (kHz)", fontsize=8)
        axes[1, col].set_ylim(0, 16)
    fig.tight_layout()
    return fig


def run_protection(audio_path, preset: str, T: int, use_umx: bool, demo_mode: bool = False):
    if not audio_path:
        raise gr.Error("请先上传音频文件或点击下方示例音乐")
    out_dir = ROOT / "frontend" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_in = ROOT / "submission" / "samples" / "input_mix.wav"
    sample_out = ROOT / "submission" / "samples" / "protected.wav"

    if demo_mode and sample_in.is_file() and sample_out.is_file():
        x_np = _load_mono_44k(sample_in)
        adv_np = _load_mono_44k(sample_out)
        n = min(len(x_np), len(adv_np))
        x_np, adv_np = x_np[:n], adv_np[:n]
        delta_np = adv_np - x_np
        snr = float(10 * np.log10((x_np**2).mean() / ((delta_np**2).mean() + 1e-12)))
        del_p = out_dir / "demo_delta_x50.wav"
        sf.write(del_p, np.clip(delta_np * 50, -1, 1), SR)
        fig = make_comparison_figure(x_np, adv_np)
        meta = {
            "模式": "预计算快速演示（UMX 异构双代理 + 编码近似 EOT）",
            "SNR_dB": round(snr, 2),
            "delta_Linf": round(float(np.abs(delta_np).max()), 5),
            "Demucs_分离人声_SIS": "0.89 → 0.106（分离破坏显著）",
            "端到端克隆音色_SIS": "0.529 → 0.407（降幅 −23.0%）",
        }
        return str(sample_out), str(del_p), fig, meta

    from src.optimize import OrpheusConfig, protect

    sur, sur2, encs, dev = ensure_models(use_umx=use_umx)
    x_np = _load_mono_44k(Path(audio_path))
    x = torch.from_numpy(x_np).unsqueeze(0).to(dev)
    ref_np = _load_mono_44k(_find_ref())
    if len(ref_np) < len(x_np):
        ref_np = np.tile(ref_np, (len(x_np) // len(ref_np)) + 1)
    x_r = torch.from_numpy(ref_np[: len(x_np)]).unsqueeze(0).to(dev)

    t0 = time.time()
    cfg = OrpheusConfig(
        T=int(T),
        lr=0.03,
        lam_SEP=10.0,
        lam_ID=1.0,
        lam_PQ=1.0,
        lam_VS=2.0,
        lam_CONT=5.0,
        eot=True,
        id_on_vocals=True,
        alt_surrogate=use_umx,
    )
    x_adv = protect(x, x_r, sur, encs, cfg, surrogate2=sur2)
    dt = time.time() - t0
    adv_np = x_adv.cpu().numpy()[0]
    delta_np = adv_np - x_np
    snr = float(10 * np.log10((x_np**2).mean() / ((delta_np**2).mean() + 1e-12)))

    adv_p = out_dir / "protected.wav"
    del_p = out_dir / "delta_x50.wav"
    sf.write(adv_p, adv_np, SR)
    sf.write(del_p, np.clip(delta_np * 50, -1, 1), SR)
    fig = make_comparison_figure(x_np, adv_np)
    meta = {
        "preset": preset,
        "T": int(T),
        "双代理_BSRNN+UMX": use_umx,
        "编码近似_EOT": True,
        "SNR_dB": round(snr, 2),
        "delta_Linf": round(float(np.abs(delta_np).max()), 5),
        "耗时_秒": round(dt, 1),
    }
    return str(adv_p), str(del_p), fig, meta


def build_ui(demo_mode: bool = False):
    sample_in = ROOT / "submission" / "samples" / "input_mix.wav"
    with gr.Blocks(title="ORPHEUS 抗源分离歌声克隆主动防御系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# ORPHEUS 抗源分离歌声克隆主动防御系统\n"
            "复现并改进 **ORPHEUS (USENIX Security 2026)**：面向“混音 → 源分离（Demucs）→ 零样本歌声克隆（Seed-VC）”全攻击链，"
            "注入人耳不可感知的对抗保护扰动（SNR ≈ 24 dB），在保护听感的同时显著削弱攻击者对歌手音色的克隆能力。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.Audio(
                    value=str(sample_in) if sample_in.is_file() else None,
                    type="filepath",
                    label="1. 上传原始音乐混音（建议 10 秒片段）",
                )
                preset = gr.Radio(
                    ["fast (T=100)", "standard (T=300)", "robust_umx (BSRNN+UMX)"],
                    value="robust_umx (BSRNN+UMX)",
                    label="2. 保护配方",
                )
                T = gr.Slider(100, 500, value=300, step=50, label="优化迭代步数 T")
                use_umx = gr.Checkbox(value=True, label="启用 UMX-L 异构双代理交替优化（推荐，穿透提升显著）")
                btn = gr.Button("生成抗分离保护音频", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    out_audio = gr.Audio(label="受保护音频（x_adv，听感接近原曲）")
                    out_delta = gr.Audio(label="保护扰动试听（δ × 50 放大）")
                out_fig = gr.Plot(label="波形与时频语谱三联对比（原始 vs 受保护 vs 扰动×50）")
                out_meta = gr.JSON(label="保护指标与配方参数")

        def _sync_preset(p):
            if p.startswith("fast"):
                return 100, False
            if p.startswith("standard"):
                return 300, False
            return 300, True

        preset.change(_sync_preset, [preset], [T, use_umx])
        btn.click(
            lambda a, p, t, u: run_protection(a, p, t, u, demo_mode=demo_mode),
            [inp, preset, T, use_umx],
            [out_audio, out_delta, out_fig, out_meta],
        )
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--demo-mode", action="store_true", help="使用内置预计算样例秒级展示（无需 GPU）")
    args = ap.parse_args()
    build_ui(demo_mode=args.demo_mode).launch(
        server_name="0.0.0.0", server_port=args.port, share=args.share
    )
