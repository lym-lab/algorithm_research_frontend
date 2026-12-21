"""Gradio entry point for the UniAP course demonstration."""

import argparse

import gradio as gr

from uniap.demo import DemoEngine


CSS = """
:root {
  --ink: #17324d;
  --muted: #5f6f7f;
  --paper: #f7f4ed;
  --accent: #e45b34;
  --line: #dce2e7;
}
.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  background: var(--paper) !important;
  color: var(--ink) !important;
  font-family: Inter, "Noto Sans SC", system-ui, sans-serif !important;
}
.hero {
  border-top: 6px solid var(--accent);
  padding: 26px 4px 16px;
}
.hero h1 { color: var(--ink); font-size: clamp(2rem, 5vw, 3.45rem); line-height: 1.02; margin: 0; }
.hero p { color: var(--muted); max-width: 720px; margin: 12px 0 0; font-size: 1rem; }
.eyebrow { color: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; letter-spacing: .12em; font-size: .76rem; font-weight: 700; }
.steps { display: flex; flex-wrap: wrap; gap: 10px 24px; padding: 12px 0 24px; border-bottom: 1px solid var(--line); }
.steps span { color: var(--muted); font-size: .9rem; }
.steps b { color: var(--ink); margin-right: 7px; }
.panel { background: rgba(255,255,255,.72); border: 1px solid var(--line); border-radius: 14px; padding: 8px; }
.status-note { border-left: 3px solid var(--accent); padding: 8px 12px; color: var(--muted); }
.primary-action { min-height: 48px; font-weight: 700 !important; }
button:focus-visible, input:focus-visible, textarea:focus-visible { outline: 3px solid rgba(228,91,52,.35) !important; outline-offset: 2px; }
@media (max-width: 720px) {
  .hero { padding-top: 18px; }
  .steps { gap: 8px 14px; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; transition-duration: .01ms !important; }
}
"""


def build_app(engine):
    choices = list(engine.checkpoints)
    initial = choices[0] if choices else None
    availability = (
        f"已发现 {len(choices)} 个检查点；模型将在首次运行时加载到 {engine.device}。"
        if choices else
        "未发现检查点。请设置 UNIAP_RESULTS_ROOT，或把 outputs/ 放在项目根目录。"
    )

    with gr.Blocks(title="UniAP 实测") as demo:
        gr.HTML("""
        <header class="hero">
          <div class="eyebrow">语音识别与合成课程大作业</div>
          <h1>UniAP 实测</h1>
          <p>上传一段语音，比较加入通用音频扰动前后的 DeepSpeech 识别结果。</p>
        </header>
        <div class="steps" aria-label="演示流程">
          <span><b>01</b>上传语音</span><span><b>02</b>选择检查点</span><span><b>03</b>运行并比较</span>
        </div>
        """)

        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes="panel"):
                gr.Markdown("### 输入与设置")
                audio_input = gr.Audio(
                    label="输入语音",
                    sources=["upload", "microphone"],
                    type="filepath",
                    format="wav",
                )
                checkpoint = gr.Dropdown(
                    label="UAP 检查点",
                    choices=choices,
                    value=initial,
                    interactive=bool(choices),
                )
                reference = gr.Textbox(
                    label="参考文本（可选）",
                    placeholder="填写后计算 CER / WER；按原样计分，建议输入小写英文",
                    lines=3,
                )
                run_button = gr.Button("开始比较", variant="primary", elem_classes="primary-action")
                gr.Markdown(availability, elem_classes="status-note")

            with gr.Column(scale=7, elem_classes="panel"):
                gr.Markdown("### 识别结果")
                with gr.Row():
                    clean_text = gr.Textbox(label="基线识别", lines=5, interactive=False)
                    attacked_text = gr.Textbox(label="攻击后识别", lines=5, interactive=False)
                with gr.Row():
                    clean_audio = gr.Audio(label="基线音频（按实验协议）", interactive=False)
                    attacked_audio = gr.Audio(label="攻击后音频", interactive=False)
                metrics_output = gr.JSON(label="本次指标")

        def run_demo(audio_path, checkpoint_label, reference_text):
            try:
                result = engine.run(audio_path, checkpoint_label, reference_text)
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
            return (
                result.clean_text,
                result.attacked_text,
                result.clean_audio,
                result.attacked_audio,
                result.metrics,
            )

        run_button.click(
            fn=run_demo,
            inputs=[audio_input, checkpoint, reference],
            outputs=[clean_text, attacked_text, clean_audio, attacked_audio, metrics_output],
            concurrency_limit=1,
        )

        gr.Markdown(
            "输入限制：最长 30 秒。指标基于未裁剪的浮点波形；音频文件保存为 16 kHz FLOAT WAV。"
        )
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", help="cpu, cuda, cuda:0; default auto-detect")
    parser.add_argument("--results-root", help="directory containing outputs/")
    args = parser.parse_args()
    engine = DemoEngine(results_root=args.results_root, device=args.device)
    app = build_app(engine)
    engine.output_dir.mkdir(parents=True, exist_ok=True)
    theme = gr.themes.Base(
        primary_hue="orange",
        neutral_hue="slate",
    )
    app.queue(default_concurrency_limit=1, max_size=8).launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        show_error=True,
        allowed_paths=[str(engine.output_dir)],
        theme=theme,
        css=CSS,
    )


if __name__ == "__main__":
    main()
