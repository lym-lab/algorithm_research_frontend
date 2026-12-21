"""加分项实验:真实信道(平台转码)下保护扰动的存活评测。

对 <exp>/x_adv.wav 施加微信/短视频平台级转码(Opus/AAC/MP3/重采样/响度归一),
再过攻击链(Demucs→Seed-VC),对比克隆向目标的相似度是否"恢复"(=扰动被信道杀死)。
输出:experiments/channel/results.ndjson
用法:python scripts/run_channel_eval.py --tag r12final [--modes opus32,aac128,mp3,rs16]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
import torch  # noqa: E402
import soundfile as sf  # noqa: E402

from src.metrics import SISMetric  # noqa: E402
from scripts.run_protect_smoke import load  # noqa: E402
from scripts.run_protected_eval import attack_chain, ROOT, SR  # noqa: E402

# 模拟信道:微信语音/视频常见 Opus 32-64k,平台视频 AAC 128k,音乐 MP3,电话级 16k 重采样
MODES = {
    "opus32": ["-c:a", "libopus", "-b:a", "32k"],
    "opus64": ["-c:a", "libopus", "-b:a", "64k"],
    "opus128": ["-c:a", "libopus", "-b:a", "128k"],
    "aac128": ["-c:a", "aac", "-b:a", "128k"],
    "mp3_128": ["-c:a", "libmp3lame", "-b:a", "128k"],
    "mp3_320": ["-c:a", "libmp3lame", "-b:a", "320k"],
    "rs16": ["-ar", "16000"],
    "loudnorm": ["-af", "loudnorm=I=-14:TP=-1.5"],
}


def transcode(src: Path, dst: Path, args_list):
    """两步转码:opus/aac/mp3 需专用容器,先编码再解回 44.1k wav。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    codec = args_list[args_list.index("-c:a") + 1] if "-c:a" in args_list else None
    ext = {"libopus": ".ogg", "aac": ".m4a", "libmp3lame": ".mp3"}.get(codec)
    if ext:
        tmp = dst.with_suffix(ext)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        *args_list, str(tmp)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                        "-ar", "44100", str(dst)], check=True)
        tmp.unlink()
    else:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                        *args_list, "-ar", "44100", str(dst)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="experiments/main/<tag> 目录")
    ap.add_argument("--modes", default="opus32,opus64,aac128,mp3_128,mp3_320,rs16,loudnorm")
    args = ap.parse_args()
    exp = ROOT / "experiments" / "main" / args.tag
    res = json.loads((exp / "result.json").read_text())
    clip = ROOT / "experiments/baseline/clips" / res["clip"]
    ref = ROOT / "experiments/baseline/clips" / res["ref"]

    out_dir = ROOT / "experiments/channel" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    sis = SISMetric(backend="resnetse", device="cuda" if torch.cuda.is_available() else "cpu")
    t_ref = load(ref)

    # 基准:原始 mix 的克隆(不保护、不过信道)
    c_raw = attack_chain(clip, ref, out_dir / "chain_raw")
    base = sis.sis(load(c_raw), t_ref, SR).item()
    # 保护后、无信道
    c_adv = attack_chain(exp / "x_adv.wav", ref, out_dir / "chain_adv")
    prot = sis.sis(load(c_adv), t_ref, SR).item()
    rows = [{"tag": args.tag, "mode": "no_channel", "SIS_clone_vs_target": round(prot, 4),
             "recovery_vs_nodef": round(prot - base, 4)}]

    for mode in args.modes.split(","):
        if mode not in MODES:
            continue
        ch_wav = out_dir / f"adv_{mode}.wav"
        transcode(exp / "x_adv.wav", ch_wav, MODES[mode])
        c_ch = attack_chain(ch_wav, ref, out_dir / f"chain_{mode}")
        v = sis.sis(load(c_ch), t_ref, SR).item()
        rows.append({"tag": args.tag, "mode": mode,
                     "SIS_clone_vs_target": round(v, 4),
                     "recovery_vs_nodef": round(v - base, 4)})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    nd = ROOT / "experiments/channel/results.ndjson"
    with nd.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"基准: no-def={base:.4f} protected={prot:.4f};各信道见上表")


if __name__ == "__main__":
    main()
