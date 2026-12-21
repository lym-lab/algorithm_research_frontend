"""Phase 1:无防御攻击链(论文 §5 的 No-Defence 设定)。

流程:mix --Demucs--> 分离人声 --Seed-VC(目标音色参考)--> 克隆歌声
指标:SIS(clone, 目标参考) —— 克隆与目标歌手相似度(越高=克隆越成功);
      SIS(clone, 分离源人声) —— 与源歌手相似度。
输出:追加一行 JSON 到 experiments/baseline/results.ndjson。
用法:python scripts/run_baseline.py --clip <mix.wav> --ref <目标参考voc.wav> [--tag no_def]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")   # 子进程同样继承

import soundfile as sf
import torch
import torchaudio.functional as AF

sys.path.insert(0, ".")
from src.metrics import SISMetric  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SR = 44100


def run(cmd, cwd=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)


def load(path: Path):
    wav, s = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    t = torch.from_numpy(wav)
    if s != SR:
        t = AF.resample(t, s, SR)
    return t.unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True, help="输入 mix.wav")
    ap.add_argument("--ref", required=True, help="目标歌手参考人声 wav")
    ap.add_argument("--tag", default="no_def")
    ap.add_argument("--workdir", default=None)
    args = ap.parse_args()

    work = Path(args.workdir or tempfile.mkdtemp(prefix="baseline_"))
    work.mkdir(parents=True, exist_ok=True)
    clip, ref = Path(args.clip).resolve(), Path(args.ref).resolve()  # 绝对路径(seed-vc 以其仓库为 CWD)

    # 1) Demucs 分离
    run([sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs",
         "-j", "2", "--out", work / "sep", clip])
    sep_voc = next((work / "sep" / "htdemucs").glob("*/vocals.wav"))
    print("分离人声:", sep_voc)

    # 2) Seed-VC 零样本转换(whisper+f0+bigvgan v2 pruned,歌声开 f0 条件)
    seedvc_out = work / "converted"
    run([sys.executable, "inference.py",
         "--source", sep_voc, "--target", ref,
         "--output", seedvc_out,
         "--checkpoint", ROOT / "checkpoints/seed-vc/"
         "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
         "--config", ROOT / "checkpoints/seed-vc/"
         "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
         "--f0-condition", "true", "--auto-f0-adjust", "true", "--fp16", "true"],
        cwd=ROOT / "repos" / "seed-vc")
    converted = sorted(seedvc_out.glob("*.wav"))[0]
    print("克隆输出:", converted)

    # 3) SIS
    sis = SISMetric(backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu")
    c, r, s = load(converted), load(ref), load(sep_voc)
    row = {
        "tag": args.tag, "clip": clip.name, "ref": ref.name,
        "SIS_clone_vs_target": round(sis.sis(c, r, SR).item(), 4),
        "SIS_clone_vs_source": round(sis.sis(c, s, SR).item(), 4),
        "converted": str(converted), "sep_voc": str(sep_voc),
    }
    out_ndjson = ROOT / "experiments/baseline/results.ndjson"
    out_ndjson.parent.mkdir(parents=True, exist_ok=True)
    with out_ndjson.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
