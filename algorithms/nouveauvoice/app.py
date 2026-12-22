from __future__ import annotations

import json
import os
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np

from nvae.metrics import pca_projection
from nvae.model import HierarchicalSpeakerNVAE
from pipeline.service import NouveauVoiceService


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_ROOT / "assets" / "source_libri.wav"
METRICS_PATH = PROJECT_ROOT / "outputs" / "nvae_metrics.json"
VALIDATION_PATH = PROJECT_ROOT / "outputs" / "validation_results.json"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "campplus_embeddings.npz"
CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "nvae_small.pt"

CSS = """
:root {
    --ink: #172033;
    --muted: #5b667a;
    --line: #d7deea;
    --surface: #f7f9fc;
    --accent: #0f766e;
}
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
    font-family: Inter, "Segoe UI", "Microsoft YaHei", sans-serif !important;
}
.topline {
    border-bottom: 1px solid var(--line);
    padding: 12px 0 18px;
    margin-bottom: 14px;
}
.topline h1 {
    margin: 0 0 8px;
    color: var(--ink);
    font-size: 30px;
    line-height: 1.2;
    letter-spacing: 0;
}
.topline p {
    margin: 0;
    color: var(--muted);
    font-size: 14px;
}
.note {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: 12px 14px;
    color: var(--ink);
    font-size: 13px;
}
"""


SERVICE = None


def service() -> NouveauVoiceService:
    global SERVICE
    if SERVICE is None:
        SERVICE = NouveauVoiceService(load_backend=True)
    return SERVICE


def build_strength_curve():
    figure, axis = plt.subplots(figsize=(7.0, 3.6), dpi=130)
    if not METRICS_PATH.exists():
        axis.text(0.5, 0.5, "Run evaluate_nvae.py first", ha="center", va="center")
        axis.set_axis_off()
        return figure
    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    strengths = [item["strength"] for item in payload["curve"]]
    cosine = [item["cosine_to_original"] for item in payload["curve"]]
    top5 = [item["top5_similarity"] for item in payload["curve"]]
    axis.plot(
        strengths,
        cosine,
        marker="o",
        linewidth=2,
        color="#0f766e",
        label="orig vs protected embedding",
    )
    axis.plot(
        strengths,
        top5,
        marker="s",
        linewidth=2,
        color="#c2410c",
        label="Top-5 diversity similarity",
    )
    axis.set_xlabel("Replaced NVAE latent groups")
    axis.set_ylabel("mean cosine similarity")
    axis.set_xticks(strengths)
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return figure


def build_pca_plot():
    figure, axis = plt.subplots(figsize=(7.0, 3.8), dpi=130)
    if not EMBEDDINGS_PATH.exists() or not CHECKPOINT_PATH.exists():
        axis.text(0.5, 0.5, "Embedding files are not ready", ha="center", va="center")
        axis.set_axis_off()
        return figure
    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=True)[
        "embeddings"
    ].astype(np.float32)
    model = HierarchicalSpeakerNVAE.from_checkpoint(str(CHECKPOINT_PATH))
    sampled, _ = model.sample_prior(
        min(500, embeddings.shape[0]),
        temperature=2.5,
    )
    sampled = sampled.detach().numpy()
    real_subset = embeddings[: min(500, embeddings.shape[0])]
    combined = np.vstack([real_subset, sampled])
    projected = pca_projection(combined)
    axis.scatter(
        projected[: len(real_subset), 0],
        projected[: len(real_subset), 1],
        s=12,
        alpha=0.55,
        color="#1d4ed8",
        label="real CAM++ embeddings",
    )
    axis.scatter(
        projected[len(real_subset) :, 0],
        projected[len(real_subset) :, 1],
        s=12,
        alpha=0.50,
        color="#c2410c",
        label="NVAE prior samples",
    )
    axis.set_xlabel("PC 1")
    axis.set_ylabel("PC 2")
    axis.grid(alpha=0.15)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    return figure


def load_validation_payload():
    if not VALIDATION_PATH.exists():
        return None
    return json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))


def build_validation_table():
    payload = load_validation_payload()
    if not payload:
        return []
    rows = []
    for row in payload["runs"]:
        rows.append(
            [
                row["case_id"],
                row["strength"],
                round(row["campplus_cosine"], 4),
                round(row["ecapa_cosine"], 4),
                round(row["privacy_gap_ecapa"], 4),
                round(row["wer"], 4),
                round(row["conversion_seconds"], 1),
            ]
        )
    return rows


def build_validation_plot():
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(9.4, 3.6),
        dpi=130,
        gridspec_kw={"width_ratios": [1.45, 1.0]},
    )
    payload = load_validation_payload()
    if not payload:
        for axis in axes:
            axis.text(0.5, 0.5, "Run run_validation.py first", ha="center", va="center")
            axis.set_axis_off()
        return figure

    summary = payload["summary"]
    strengths = [row["strength"] for row in summary]
    axes[0].plot(
        strengths,
        [row["mean_campplus_cosine"] for row in summary],
        marker="o",
        linewidth=2,
        color="#0f766e",
        label="CAM++ cosine",
    )
    axes[0].plot(
        strengths,
        [row["mean_ecapa_cosine"] for row in summary],
        marker="s",
        linewidth=2,
        color="#7c3aed",
        label="ECAPA cosine",
    )
    axes[0].set_xticks(strengths)
    axes[0].set_xlabel("Replaced NVAE groups")
    axes[0].set_ylabel("source vs output cosine")
    axes[0].set_ylim(bottom=0.0)
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title("Speaker similarity", fontsize=10)

    axes[1].plot(
        strengths,
        [row["mean_wer"] * 100.0 for row in summary],
        marker="^",
        linewidth=2,
        color="#c2410c",
    )
    axes[1].set_xticks(strengths)
    axes[1].set_xlabel("Replaced NVAE groups")
    axes[1].set_ylabel("WER (%)")
    axes[1].set_ylim(bottom=0.0)
    axes[1].grid(alpha=0.2)
    axes[1].set_title("Whisper-tiny WER", fontsize=10)
    figure.tight_layout()
    return figure


def validation_choices():
    payload = load_validation_payload()
    if not payload:
        return []
    return [
        f"{row['case_id']} · N={row['strength']}"
        for row in payload["runs"]
    ]


def show_validation_audio(choice):
    payload = load_validation_payload()
    if not payload or not choice:
        return None, ""
    case_id, strength_text = choice.split(" · N=")
    strength = int(strength_text)
    for row in payload["runs"]:
        if row["case_id"] == case_id and row["strength"] == strength:
            text = "\n".join(
                [
                    f"参考文本：{row['transcript']}",
                    f"匿名语音转写：{row['anonymized_asr']}",
                    f"CAM++ 余弦：{row['campplus_cosine']:.4f}",
                    f"ECAPA 余弦：{row['ecapa_cosine']:.4f}",
                    f"WER：{row['wer'] * 100:.2f}%",
                ]
            )
            return row["audio_path"], text
    return None, ""


def format_metrics(metrics: dict) -> str:
    return "\n".join(
        [
            f"匿名强度：替换 {metrics['strength_groups']} / 8 组",
            f"原声 vs 伪说话人 embedding 余弦：{metrics['cosine_source_vs_pseudo_embedding']:.4f}",
            f"原声 vs 匿名输出余弦：{metrics['cosine_source_vs_anonymized_output']:.4f}",
            f"伪说话人 vs 匿名输出余弦：{metrics['cosine_pseudo_vs_anonymized_output']:.4f}",
            f"隐私间隔 1-cos：{metrics['privacy_gap']:.4f}",
            f"转换耗时：{metrics['conversion_seconds']:.1f} 秒",
            f"输出时长：{metrics['duration_seconds']:.2f} 秒",
        ]
    )


def generate(source_audio, strength, seed):
    if source_audio is None:
        raise gr.Error("请先上传一段语音。")
    output_path, metrics = service().generate_anonymized_audio(
        source_audio,
        strength=int(strength),
        seed=int(seed),
    )
    return output_path, metrics, format_metrics(metrics)


def build_app() -> gr.Blocks:
    gr.close_all()
    with gr.Blocks(css=CSS, title="NouveauVoice 简化复现") as demo:
        gr.HTML(
            """
            <div class="topline">
              <h1>NouveauVoice 简化复现</h1>
              <p>NVAE 层级伪说话人生成 + CosyVoice2 语音转换</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                source_audio = gr.Audio(
                    label="输入语音",
                    type="filepath",
                    value=str(DEFAULT_SOURCE),
                )
                strength = gr.Slider(
                    minimum=1,
                    maximum=8,
                    value=6,
                    step=1,
                    label="伪说话人替换强度（潜变量组数）",
                )
                seed = gr.Number(
                    value=42,
                    precision=0,
                    label="随机种子",
                )
                run_button = gr.Button(
                    "生成匿名语音",
                    variant="primary",
                )
            with gr.Column(scale=5):
                output_audio = gr.Audio(
                    label="匿名输出语音",
                    type="filepath",
                )
                metric_text = gr.Textbox(
                    label="本次结果",
                    lines=7,
                    interactive=False,
                )

        with gr.Row():
            metric_json = gr.JSON(label="完整指标")

        with gr.Row():
            strength_plot = gr.Plot(label="匿名强度曲线")
            pca_plot = gr.Plot(label="真实与生成 embedding 分布")

        with gr.Accordion("实验验证：3 个案例 × 强匿名强度", open=True):
            gr.Markdown(
                "对比 CAM++ 与独立 ECAPA 说话人余弦，并用 Whisper tiny "
                "检查匿名后语音是否仍可被正确转写。"
            )
            validation_table = gr.Dataframe(
                headers=[
                    "Case",
                    "Strength",
                    "CAM++ cosine",
                    "ECAPA cosine",
                    "Privacy gap",
                    "WER",
                    "Seconds",
                ],
                value=build_validation_table(),
                interactive=False,
                wrap=True,
            )
            validation_plot = gr.Plot(
                value=build_validation_plot(),
                label="验证汇总",
            )
            with gr.Row():
                validation_choice = gr.Dropdown(
                    choices=validation_choices(),
                    value=validation_choices()[0] if validation_choices() else None,
                    label="验证案例回放",
                )
                validation_audio = gr.Audio(
                    label="验证输出语音",
                    type="filepath",
                )
                validation_text = gr.Textbox(
                    label="转写与指标",
                    lines=5,
                    interactive=False,
                )
            validation_choice.change(
                show_validation_audio,
                inputs=validation_choice,
                outputs=[validation_audio, validation_text],
            )
            if validation_choices():
                demo.load(
                    show_validation_audio,
                    inputs=validation_choice,
                    outputs=[validation_audio, validation_text],
                )

        gr.HTML(
            """
            <div class="note">
              简化范围：使用 LibriSpeech test-clean 的 40 位说话人和 1000 条语音，
              单后端 CosyVoice2-NV；目标是验证论文核心链路，不包含 FACodec、
              TFG、完整 1000 条 EER/WER/UAR 协议。
            </div>
            """
        )

        run_button.click(
            generate,
            inputs=[source_audio, strength, seed],
            outputs=[output_audio, metric_json, metric_text],
        )

        demo.load(
            lambda: (build_strength_curve(), build_pca_plot()),
            outputs=[strength_plot, pca_plot],
        )

    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name=os.environ.get("APP_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("APP_PORT", "7862")),
        inbrowser=False,
        show_error=True,
    )
