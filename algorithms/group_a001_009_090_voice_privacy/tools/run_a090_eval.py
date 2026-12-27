"""运行 a090 的上游评测脚本 `run_evaluation.py`（自动注入本地 Whisper ASR shim + 内存防护）。

为什么需要这层封装：
1. 上游 `evaluation/utility/asr/evaluate_asr.py` 走 `SpeechRecognition` -> `WhisperASR`，
   不装 `a090_asr_shim` 会去 HuggingFace 下载 3 GB 的 `openai/whisper-large-v3`；
2. 15 GB 服务器上把 ASV 与 Whisper-large-v3 放在同一进程里容易 OOM；
   本脚本支持 `--step asv` / `--step asr` 两段式分别运行，自动改写临时 config 的 `eval_steps`。

用法：
    # 1) 只跑 ASV（隐私 EER，含 Libri + VCTK common/diverse）
    /opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \\
        --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asv

    # 2) 另起进程跑 ASR（效用 WER/PER，走本地 large-v3.pt）
    /opt/e2e-a090-venv/bin/python tools/run_a090_eval.py \\
        --config /opt/e2e-repro/deploy/a090_eval_vpc.yaml --step asr
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party" / "speaker-anonymization"


def _patch_eval_steps(src_cfg: Path, step: str, eval_data_dir: str | None, exp_dir: str | None = None) -> Path:
    """按 --step（asv/asr/all）和可选 --eval-data-dir / --exp-dir 生成临时 YAML（保留 !ref 标签）。"""
    text = src_cfg.read_text(encoding="utf-8")
    if eval_data_dir or exp_dir:
        lines = []
        for line in text.splitlines():
            s = line.strip()
            if eval_data_dir and s.startswith("eval_data_dir:"):
                lines.append(f"eval_data_dir: {eval_data_dir}")
            elif exp_dir and s.startswith("exp_dir:"):
                lines.append(f"exp_dir: {exp_dir}")
            else:
                lines.append(line)
        text = "\n".join(lines) + "\n"

    if step != "all":
        import re

        block = "eval_steps:\n  privacy:\n    - asv\n" if step == "asv" else "eval_steps:\n  utility:\n    - asr\n"
        pattern = re.compile(r"^eval_steps:\n(?:[ \t]+.*\n)*", re.MULTILINE)
        if pattern.search(text):
            text = pattern.sub(block, text, count=1)
        else:
            text = text + "\n" + block

    tmp = Path(tempfile.gettempdir()) / f"a090_eval_{step}_{os.getpid()}.yaml"
    tmp.write_text(text, encoding="utf-8")
    return tmp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "deploy" / "a090_eval_vpc.yaml"))
    ap.add_argument("--step", default="asv", choices=["asv", "asr", "all"],
                    help="15 GB 服务器建议分两次跑：先 --step asv，再 --step asr")
    ap.add_argument("--eval-data-dir", default="", help="可选：覆盖 config 里的 eval_data_dir（如 B2 输出目录）")
    ap.add_argument("--exp-dir", default="", help="可选：覆盖 config 里的 exp_dir（隔离 B2 与 GANmulti 输出）")
    ap.add_argument("--gpu-ids", default="0")
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cand_repo = REPO / "configs" / cfg_path
        cfg_path = cand_repo if cand_repo.exists() else (ROOT / cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {cfg_path}")

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MALLOC_TRIM_THRESHOLD_", "100000000")
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    if args.step == "asr":
        os.environ.setdefault("A090_KEEP_ASR", "1")

    import tools.a090_asr_shim as shim  # noqa: PLC0415

    shim.install()

    run_cfg = _patch_eval_steps(cfg_path, args.step, args.eval_data_dir or None, args.exp_dir or None)
    try:
        sys.argv = [str(REPO / "run_evaluation.py"), "--config", str(run_cfg), "--gpu_ids", args.gpu_ids]
        runpy.run_path(str(REPO / "run_evaluation.py"), run_name="__main__")
    finally:
        try:
            run_cfg.unlink(missing_ok=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
