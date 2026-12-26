"""在受害者说话人（a009 的 70 条训练样本）上微调 Coqui TTS，得到"克隆模型"。

论文（a009 §5.1）用 6 个 TTS 克隆受害者语音。其中 YourTTS 是零样本可直接克隆，
其余 5 个（Speedy-Speech / FastPitch / Glow-TTS / Tacotron2-DDC / DCA）是 LJSpeech
**单说话人**模型，必须先在受害者数据上微调——这就是本脚本要做的事。

流程（不自动跑，只准备）：
    1. 从 manifest 取 split=train 的 70 条 → 建 LJSpeech 风格数据集（wavs/ + metadata.csv）
    2. 读缓存里的预训练 config.json，注入 dataset / output_path / 训练超参
    3. 生成 `config_finetune.json`，并打印（或执行）Coqui 官方训练入口：
         python -m TTS.bin.train_tts --config_path config_finetune.json \
             --coqpit.run_name <tts>_ft --restore_path <cache>/<tts>/model_file.pth

文本来源：LibriSpeech 的 `*.trans.txt`（与数据同目录）。

用法：
    python tools/tts_finetune.py --tts fast_pitch --manifest librispeech_spk4446_n100 --outdir results/tts_ft
    python tools/tts_finetune.py --tts fast_pitch ... --run     # 真正启动训练
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CACHE = {
    "speedy_speech": "tts_models--en--ljspeech--speedy-speech",
    "fast_pitch": "tts_models--en--ljspeech--fast_pitch",
    "glow_tts": "tts_models--en--ljspeech--glow-tts",
    "tacotron2_ddc": "tts_models--en--ljspeech--tacotron2-DDC",
    "tacotron2_dca": "tts_models--en--ljspeech--tacotron2-DCA",
}


def transcript_for(wav_path: str) -> str | None:
    chap = os.path.dirname(wav_path)
    base = os.path.splitext(os.path.basename(wav_path))[0]
    for tf in glob.glob(os.path.join(chap, "*.trans.txt")):
        for line in open(tf, encoding="utf-8"):
            parts = line.strip().split(" ", 1)
            if len(parts) == 2 and parts[0] == base:
                return parts[1]
    return None


def _load_json_lenient(path: str) -> dict:
    """Coqui 的部分 config.json 带 `//` 注释（不是合法 JSON），先剥注释再解析。"""
    raw = open(path, encoding="utf-8").read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        out, in_str, esc = [], False, False
        i = 0
        while i < len(raw):
            ch = raw[i]
            if in_str:
                out.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
                continue
            if ch == "/" and i + 1 < len(raw) and raw[i + 1] == "/":
                while i < len(raw) and raw[i] != "\n":
                    i += 1
                continue
            out.append(ch)
            i += 1
        return json.loads("".join(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", required=True, choices=sorted(CACHE))
    ap.add_argument("--manifest", default="librispeech_spk4446_n100")
    ap.add_argument("--cache", default="/opt/e2e-repro/.cache/tts_models/tts")
    ap.add_argument("--outdir", default="results/tts_ft")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--restore-path", default="", help="续训权重路径（留空则用预训练 model_file.pth）")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--python", default=os.environ.get("E2E_TTS_PYTHON", "/opt/e2e-tts-venv/bin/python"),
                    help="训练要用装了 TTS 的 venv 解释器")
    args = ap.parse_args()

    from src.core.io import read_manifest  # noqa: PLC0415

    rows = [r for r in read_manifest(os.path.join(ROOT, "data", "manifests", f"{args.manifest}.jsonl"))
            if r.get("split") == "train"]
    if not rows:
        print("manifest 里没有 split=train 的样本")
        return 1

    work = os.path.join(ROOT, args.outdir, args.tts)
    wavs = os.path.join(work, "wavs")
    os.makedirs(wavs, exist_ok=True)
    meta = os.path.join(work, "metadata.csv")
    n = 0
    with open(meta, "w", encoding="utf-8") as f:
        for r in rows:
            src = os.path.join(ROOT, r["path"])
            text = transcript_for(src)
            if not text:
                continue
            utt = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(wavs, f"{utt}.wav")
            if not os.path.exists(dst):
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, dst], check=True)
            f.write(f"{utt}|{text}|{text}\n")
            n += 1
    print(f"dataset: {n} 条 -> {work}")

    cache_dir = os.path.join(args.cache, CACHE[args.tts])
    cfg = _load_json_lenient(os.path.join(cache_dir, "config.json"))
    cfg.update({
        "output_path": os.path.join(work, "run"),
        "run_name": f"{args.tts}_ft",
        "batch_size": args.batch_size,
        "eval_batch_size": args.batch_size,
        "num_loader_workers": 2,
        "epochs": args.epochs,
        "lr": args.lr,
        # 70 条样本时默认 eval_split_size=0.1 会触发 "not enough samples" 断言
        "eval_split_size": 0.05,
        "save_step": 1000,
        "print_step": 20,
        "datasets": [{
            "formatter": "ljspeech",
            "path": work,
            "meta_file_train": "metadata.csv",
            "meta_file_val": "",
            "language": "en",
        }],
    })
    # 有些模型的 config 里 min/max_text_len 是 None，dataset.filter_by_length 会 TypeError
    if not cfg.get("min_text_len"):
        cfg["min_text_len"] = 1
    if not cfg.get("max_text_len"):
        cfg["max_text_len"] = 500
    cfg_path = os.path.join(work, "config_finetune.json")
    # 部分模型的 config.json 里有 NaN/Infinity，python 的 json.dump 会写成
    # `NaN` 字面量（非严格 JSON），TTS 再用 json.load 读就会 JSONDecodeError
    import math

    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_clean(v) for v in o]
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        return o

    json.dump(_clean(cfg), open(cfg_path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("config ->", cfg_path)

    restore_pth = args.restore_path or os.path.join(cache_dir, "model_file.pth")
    cmd = [args.python, "-m", "TTS.bin.train_tts",
           "--config_path", cfg_path,
           "--coqpit.run_name", f"{args.tts}_ft",
           "--coqpit.output_path", os.path.join(work, "run"),
           "--restore_path", restore_pth]
    print("cmd:", " ".join(cmd))
    if args.run:
        return subprocess.call(cmd)
    print("（未加 --run，只生成数据集与配置）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
