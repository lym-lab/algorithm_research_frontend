"""生成 ORPHEUS 项目报告与汇报 PPT 所需的全部高清可视化图表（300 DPI）。

运行位置：在包含 experiments/ 的项目根目录运行：
  venv/bin/python scripts/generate_report_figures.py --out report/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal as sig
from scipy.io import wavfile

SR = 44100

# 字体回退：Windows 雅黑 / Linux Noto Sans CJK / WenQuanYi / DejaVu
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
    "WenQuanYi Zen Hei", "WenQuanYi Micro Hei", "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

PRIMARY = "#1E3A8A"
TEAL = "#0D9488"
ACCENT = "#EA580C"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"
RED = "#DC2626"


def load_mono(p: Path):
    try:
        import soundfile as sf
        w, s = sf.read(p, dtype="float32")
    except Exception:
        s, w = wavfile.read(p)
        if np.issubdtype(w.dtype, np.integer):
            w = w.astype(np.float32) / float(np.iinfo(w.dtype).max)
        else:
            w = w.astype(np.float32)
    if w.ndim > 1:
        w = w.mean(axis=1)
    return w, s


def draw_fig1_architecture(out_dir: Path):
    """图 1：ORPHEUS 复现与四项改进总体架构图（自绘示意图）。"""
    fig, ax = plt.subplots(figsize=(12.5, 5.2), dpi=300)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#EFF6FF", ec=PRIMARY, tc="#0F172A", lw=1.4, fs_t=9.5, fs_b=8.0):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        if body:
            ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                    fontsize=fs_t, fontweight="bold", color=ec)
            ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                    fontsize=fs_b, color=tc, linespacing=1.3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fs_t, fontweight="bold", color=ec)

    def arrow(x1, y1, x2, y2, color=SLATE, ls="-", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, linestyle=ls,
                            connectionstyle=f"arc3,rad={rad}"),
        )

    # 顶栏标题
    ax.text(6.25, 4.92, "ORPHEUS 复现与改进总体框架（含抗分离优化循环 + 真实信道 + 端到端攻击链评测）",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=PRIMARY)

    # 左侧：防御生成区底框
    bg1 = patches.FancyBboxPatch((0.15, 0.25), 7.85, 4.35, boxstyle="round,pad=0.06,rounding_size=0.15",
                                 facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--")
    ax.add_patch(bg1)
    ax.text(0.35, 4.42, "防御优化阶段（Adam, T=500, ε=0.015, δ=ε·tanh(p)）",
            fontsize=8.5, fontweight="bold", color=PRIMARY)

    # 右侧：真实攻击与三维评测区底框
    bg2 = patches.FancyBboxPatch((8.25, 0.25), 4.10, 4.35, boxstyle="round,pad=0.06,rounding_size=0.15",
                                 facecolor="#FFF7ED", edgecolor="#FDBA74", linewidth=1.2, linestyle="--")
    ax.add_patch(bg2)
    ax.text(8.42, 4.42, "黑盒真实攻击链与评测（加分项含转码信道）",
            fontsize=8.5, fontweight="bold", color=ACCENT)

    # 节点：输入与 EOT
    box(0.35, 2.75, 1.55, 1.25, "原始混音 x", "+ 可学习扰动 δ\n(||δ||_∞ ≤ 0.015)", fc="#FFFFFF", ec=PRIMARY)
    box(2.20, 2.75, 1.65, 1.25, "Codec-EOT [改进]", "增益/噪声/时移\n+ 可微编码近似", fc="#FFF7ED", ec=ACCENT)
    box(4.15, 2.75, 1.75, 1.25, "异构双代理 [改进]", "偶步: BSRNN(带mask)\n奇步: UMX-L(波形级)", fc="#FFF7ED", ec=ACCENT)

    # 三大损失 + 改进损失
    box(6.15, 3.30, 1.65, 0.90, "L_SEP + L_VS/SWAP", "掩码误导 + 跨轨混淆\n+ 人声能量抑制", fc="#EFF6FF", ec=PRIMARY, fs_t=8.5, fs_b=7.5)
    box(6.15, 2.05, 1.65, 1.00, "L_ID (三编码器)", "ResNetSE + HuBERT\n+ Whisper [改进]", fc="#ECFDF5", ec=TEAL, fs_t=8.5, fs_b=7.5)
    box(6.15, 0.55, 1.65, 1.20, "L_PQ (听感约束)", "可微 Chroma 和声对齐\n+ Bark 心理声学掩蔽\n(SNR ≈ 24 dB)", fc="#F5F3FF", ec="#6D28D9", fs_t=8.5, fs_b=7.5)

    # 反向传播提示
    box(0.35, 0.55, 5.50, 1.15, "联合总损失反向更新扰动参数 p（含 NaN 梯度守卫）",
        "L = λ_SEP·L_SEP + λ_ID·L_ID + λ_PQ·L_PQ + λ_VS·||v_adv||^2 + λ_CONT·L_CONT（可选 L_SWAP / L_F0）",
        fc="#FFFFFF", ec="#475569", fs_t=8.8, fs_b=7.8)

    # 右侧攻击链
    box(8.50, 3.25, 3.60, 0.85, "真实发布信道（加分项评测）", "Opus 32/64k · MP3 128/320k · AAC · 16k · 响度", fc="#FFFFFF", ec=ACCENT, fs_t=8.5, fs_b=7.5)
    box(8.50, 2.05, 3.60, 0.90, "黑盒源分离 → 零样本 SVC", "Demucs (htdemucs) 提人声 → Seed-VC 克隆", fc="#FFFFFF", ec=PRIMARY, fs_t=8.5, fs_b=7.8)
    box(8.50, 0.55, 3.60, 1.20, "双视角 × 三维定量评测", "主威胁(--target): 受害者音色 SIS 降幅\n内容视角(--source): 歌词 CER · 旋律 F0\n听感与鲁棒: SNR · Bark 阈值 · 抗净化", fc="#ECFDF5", ec=TEAL, fs_t=8.5, fs_b=7.6)

    # 连线
    arrow(1.90, 3.38, 2.20, 3.38, PRIMARY)
    arrow(3.85, 3.38, 4.15, 3.38, ACCENT)
    arrow(5.90, 3.65, 6.15, 3.72, PRIMARY)
    arrow(5.90, 3.05, 6.15, 2.55, TEAL)
    arrow(1.12, 2.75, 1.12, 1.70, "#6D28D9", ls=":")
    arrow(5.85, 1.12, 6.15, 1.12, "#6D28D9")
    arrow(6.98, 2.05, 6.98, 1.75, SLATE)
    arrow(3.10, 1.70, 1.35, 2.75, RED, ls="--", rad=-0.18)
    ax.text(2.45, 2.15, "dL/dp 反向更新", fontsize=7.8, color=RED, fontweight="bold")

    # 左到右输出保护音频
    arrow(7.80, 3.72, 8.50, 3.72, ACCENT)
    arrow(10.30, 3.25, 10.30, 2.95, ACCENT)
    arrow(10.30, 2.05, 10.30, 1.75, TEAL)

    fig.tight_layout(pad=0.3)
    out = out_dir / "fig1_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out)


def draw_fig2_case_waveform_spec(root: Path, out_dir: Path, tag: str = "e_full_umx"):
    """图 2：真实案例波形与语谱三联对比（原始混音 vs 受保护混音 vs 扰动×50）。"""
    exp = root / "experiments/main" / tag
    res = json.loads((exp / "result.json").read_text())
    clip = root / "experiments/baseline/clips" / res["clip"]
    x, _ = load_mono(clip)
    x_adv, _ = load_mono(exp / "x_adv.wav")
    n = min(len(x), len(x_adv))
    x, x_adv = x[:n], x_adv[:n]
    d = x_adv - x
    t = np.arange(n) / SR
    snr = 10 * np.log10((x**2).mean() / ((d**2).mean() + 1e-12))
    linf = np.abs(d).max()

    fig, axes = plt.subplots(2, 3, figsize=(13, 5.6), dpi=300)
    panels = [
        (x, "原始混音 x", PRIMARY),
        (x_adv, f"受保护混音 x_adv (SNR={snr:.2f} dB)", TEAL),
        (d * 50, f"保护扰动 δ×50 (max|δ|={linf:.4f})", ACCENT),
    ]
    for c, (wav, title, col) in enumerate(panels):
        axes[0, c].plot(t, wav, lw=0.3, color=col)
        axes[0, c].set_title(title, fontsize=10, fontweight="bold")
        axes[0, c].set_xlabel("时间 (s)", fontsize=8.5)
        axes[0, c].set_ylim(-1.05, 1.05)
        axes[0, c].grid(alpha=0.2)
        if c == 0:
            axes[0, c].set_ylabel("归一化幅值", fontsize=8.5)

        f, tt, S = sig.spectrogram(wav, SR, nperseg=1024, noverlap=768)
        im = axes[1, c].pcolormesh(tt, f / 1000.0, 10 * np.log10(S + 1e-10),
                                   shading="auto", cmap="magma", vmin=-105, vmax=-30)
        axes[1, c].set_title(f"{title.split('(')[0].strip()} · 时频语谱", fontsize=9.5)
        axes[1, c].set_xlabel("时间 (s)", fontsize=8.5)
        axes[1, c].set_ylim(0, 16)
        if c == 0:
            axes[1, c].set_ylabel("频率 (kHz)", fontsize=8.5)
    fig.suptitle(f"案例可视化（{tag} · Al James 10s 片段）：听感近乎无损，扰动被约束于音乐和声与掩蔽区",
                 fontsize=11.5, fontweight="bold", color=PRIMARY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "fig2_case_waveform_spec.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out)


def draw_fig3_demucs_penetration(root: Path, out_dir: Path, tag: str = "e_full_umx"):
    """图 3：逐环攻破分离器柱状图 + Demucs 分离人声真实语谱对比。"""
    exp = root / "experiments/main" / tag
    raw_voc_p = next((exp / "chain_raw/sep/htdemucs").glob("*/vocals.wav"))
    adv_voc_p = next((exp / "chain_adv/sep/htdemucs").glob("*/vocals.wav"))
    v_raw, _ = load_mono(raw_voc_p)
    v_adv, _ = load_mono(adv_voc_p)

    fig = plt.figure(figsize=(13.2, 4.6), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.25)

    # 左：逐环攻破柱状图
    ax0 = fig.add_subplot(gs[0, 0])
    labels = ["基础复现\n(无EOT)", "+EOT\n变换", "+VS\n抑制", "+Whisper\n集成", "+UMX\n(T=300)", "+UMX\n(T=500)"]
    vals = [0.89, 0.76, 0.58, 0.50, 0.194, 0.106]
    colors = ["#94A3B8", "#3B82F6", "#2563EB", PRIMARY, "#F97316", ACCENT]
    bars = ax0.bar(range(len(labels)), vals, color=colors, width=0.58, edgecolor="white")
    for b, v in zip(bars, vals):
        ax0.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    ax0.set_xticks(range(len(labels)))
    ax0.set_xticklabels(labels, fontsize=8.0)
    ax0.set_ylim(0, 1.05)
    ax0.set_ylabel("Demucs 分离人声 SIS（越低破坏越深）", fontsize=8.5)
    ax0.set_title("① 逐环攻破黑盒分离器（SNR ≈ 24–25 dB）", fontsize=10, fontweight="bold", color=PRIMARY)
    ax0.grid(axis="y", alpha=0.25)

    # 中/右：Demucs 分离人声语谱对比
    for idx, (wav, title, col) in enumerate([
        (v_raw, "② 无保护混音 → Demucs 提取人声", PRIMARY),
        (v_adv, "③ 受保护混音 → Demucs 提取人声 (SIS=0.11)", ACCENT),
    ]):
        ax = fig.add_subplot(gs[0, idx + 1])
        f, tt, S = sig.spectrogram(wav, SR, nperseg=1024, noverlap=768)
        ax.pcolormesh(tt, f / 1000.0, 10 * np.log10(S + 1e-10),
                      shading="auto", cmap="inferno", vmin=-105, vmax=-30)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color=col)
        ax.set_xlabel("时间 (s)", fontsize=8.5)
        ax.set_ylim(0, 10)
        if idx == 0:
            ax.set_ylabel("频率 (kHz)", fontsize=8.5)

    fig.tight_layout()
    out = out_dir / "fig3_demucs_penetration.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out)


def draw_fig4_main_and_ablation(root: Path, out_dir: Path):
    """图 4：主威胁模型端到端保护结果（5 片段 + 单/双代理对照）与组件消融贡献。"""
    summary_p = root / "experiments/verify_target_role/summary_all.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=300)

    # 左：主威胁模型（--target=受保护分离人声）克隆相似度对比
    if summary:
        rows = summary["main"]
        order = ["r12final", "e_full_umx", "f01", "f02", "f03", "f04", "f05"]
        rmap = {r["tag"]: r for r in rows}
        items = [rmap[k] for k in order if k in rmap]
        names = ["r12\n(单代理)", "e_full\n(UMX双代理)", "f01", "f02", "f03", "f04", "f05\n(低基线)"]
        raw_v = [r["raw_mean"] for r in items]
        adv_v = [r["adv_mean"] for r in items]
        x = np.arange(len(items))
        w = 0.36
        b1 = ax1.bar(x - w / 2, raw_v, w, label="无防御攻击链 (No-Defence)", color="#94A3B8")
        b2 = ax1.bar(x + w / 2, adv_v, w, label="ORPHEUS+改进保护后", color=PRIMARY)
        for i, r in enumerate(items):
            drop = r["drop_mean"]
            col = ACCENT if drop > 0.05 else SLATE
            ymax = max(r["raw_mean"], r["adv_mean"])
            ax1.text(x[i], ymax + 0.025, f"{-drop:+.2f}" if drop > 0 else f"{-drop:+.2f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold", color=col)
        ax1.axvline(1.5, color="#CBD5E1", linestyle="--", lw=1.0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=8)
        ax1.set_ylim(0, 0.86)
        ax1.set_ylabel("克隆歌声 vs 受害歌手音色相似度 SIS（越低越安全）", fontsize=8.5)
        ax1.set_title("① 主威胁模型端到端音色保护（f01–f05 均值降幅 21.6%）", fontsize=10, fontweight="bold", color=PRIMARY)
        ax1.legend(fontsize=8, loc="upper right")
        ax1.grid(axis="y", alpha=0.25)

    # 右：组件消融实验 + 源端内容 CER 恶化
    abl_labels = ["完整配方\n(r12)", "− 污染项\nCONT", "− Whisper\n编码器", "− EOT\n变换期望", "− 损失位置\nid_on_voc", "− 人声抑制\nVS"]
    abl_vals = [0.0354, 0.0265, -0.0113, -0.0492, -0.0668, -0.0842]
    abl_cols = [TEAL if v > 0 else "#DC2626" for v in abl_vals]
    y = np.arange(len(abl_labels))
    bars = ax2.barh(y, abl_vals, color=abl_cols, height=0.58)
    ax2.axvline(0, color="#334155", lw=1.0)
    for b, v in zip(bars, abl_vals):
        off = 0.004 if v >= 0 else -0.004
        ha = "left" if v >= 0 else "right"
        ax2.text(v + off, b.get_y() + b.get_height() / 2, f"{v:+.3f}",
                 va="center", ha=ha, fontsize=8.5, fontweight="bold", color="#0F172A")
    ax2.set_yticks(y)
    ax2.set_yticklabels(abl_labels, fontsize=8.5)
    ax2.set_xlim(-0.115, 0.065)
    ax2.set_xlabel("SIS 降幅 Δdrop（移除核心组件后效果翻负）", fontsize=8.5)
    ax2.set_title("② 关键组件消融贡献（VS / id_on_vocals / EOT 缺一不可）", fontsize=10, fontweight="bold", color=PRIMARY)
    ax2.invert_yaxis()
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    out = out_dir / "fig4_main_and_ablation.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out)


def draw_fig5_channel_and_mechanism(root: Path, out_dir: Path):
    """图 5：加分项——真实信道转码影响（r12 vs r13 Codec-EOT）与频带重塑机理。"""
    summary_p = root / "experiments/verify_target_role/summary_all.json"
    summary = json.loads(summary_p.read_text()) if summary_p.exists() else None
    mech_p = root / "experiments/channel/r12final/mechanism.json"
    mech = json.loads(mech_p.read_text()) if mech_p.exists() else []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=300)

    # 左：若真方向信道数据已跑完则展示真方向保护降幅，否则展示原信道恢复量
    if summary and summary.get("channel"):
        ch = summary["channel"]
        modes = ["adv", "opus32", "opus64", "mp3_128", "mp3_320", "aac128", "rs16", "loudnorm"]
        m_labels = ["无信道", "Opus\n32k", "Opus\n64k", "MP3\n128k", "MP3\n320k", "AAC\n128k", "16k\n重采样", "响度\n归一"]
        r12_drop = [ch["r12final"]["drop_vs_raw"].get(m, 0.0) for m in modes]
        r13_drop = [ch["r13_codeceot"]["drop_vs_raw"].get(m, 0.0) for m in modes]
        x = np.arange(len(modes))
        w = 0.36
        ax1.bar(x - w / 2, r12_drop, w, label="改进前 r12（常规 EOT）", color="#94A3B8")
        ax1.bar(x + w / 2, r13_drop, w, label="改进后 r13（编码近似 EOT）", color=ACCENT)
        ax1.axhline(0, color="#334155", lw=0.9)
        for i in range(len(modes)):
            ax1.text(x[i] - w / 2, r12_drop[i] + (0.008 if r12_drop[i] >= 0 else -0.015),
                     f"{r12_drop[i]:+.2f}", ha="center", fontsize=6.8, color="#475569")
            ax1.text(x[i] + w / 2, r13_drop[i] + (0.008 if r13_drop[i] >= 0 else -0.015),
                     f"{r13_drop[i]:+.2f}", ha="center", fontsize=6.8, fontweight="bold", color=ACCENT)
        ax1.set_xticks(x)
        ax1.set_xticklabels(m_labels, fontsize=7.8)
        ax1.set_ylim(-0.045, 0.285)
        ax1.set_ylabel("相对无防御的音色保护降幅 DROP（越高越稳健）", fontsize=8.5)
        ax1.set_title("① 8 种真实信道下的音色保护存活率（r12 vs r13）", fontsize=10, fontweight="bold", color=PRIMARY)
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

    # 右：频带重塑机理图（重绘高清中文版）
    bands = ["80-123", "123-190", "190-294", "294-455", "455-703", "703-1087", "1087-1681", "1.68k-16k"]
    styles = [
        ("原始δ", PRIMARY, "-", "o", 2.2),
        ("opus32", ACCENT, "-", "s", 2.2),
        ("mp3_128", TEAL, "--", "^", 1.8),
        ("aac128", "#7C3AED", "-.", "D", 1.8),
        ("rs16", SLATE, ":", "v", 1.6),
    ]
    mmap = {r["mode"]: r for r in mech}
    for mode, col, ls, mk, lw in styles:
        if mode in mmap:
            r = mmap[mode]
            ax2.plot(range(8), r["band_dist"], color=col, linestyle=ls, marker=mk, lw=lw, markersize=5,
                     label=f"{mode} (残余比 {r['energy_residual_ratio']:.2f})")
    ax2.annotate("Opus 32k 将 39.6% 能量\n重压至 1.1–1.7 kHz 中频",
                 xy=(6, 0.3955), xytext=(3.1, 0.36),
                 arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2),
                 fontsize=8, fontweight="bold", color=ACCENT,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=ACCENT, lw=0.8))
    ax2.set_xticks(range(8))
    ax2.set_xticklabels(bands, rotation=22, fontsize=7.8)
    ax2.set_ylabel("频带能量占比", fontsize=8.5)
    ax2.set_ylim(0, 0.46)
    ax2.set_title("② 转码信道失效机理：扰动频谱重塑与 Bark 掩蔽（超阈值率 <0.03%）", fontsize=9.8, fontweight="bold", color=PRIMARY)
    ax2.legend(fontsize=7.6, loc="upper left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out = out_dir / "fig5_channel_and_mechanism.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("SAVED:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="report/figures")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_fig1_architecture(out_dir)
    draw_fig2_case_waveform_spec(root, out_dir)
    draw_fig3_demucs_penetration(root, out_dir)
    draw_fig4_main_and_ablation(root, out_dir)
    draw_fig5_channel_and_mechanism(root, out_dir)
    print("ALL FIGURES GENERATED IN:", out_dir)


if __name__ == "__main__":
    main()
