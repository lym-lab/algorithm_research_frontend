"""旋律维度终审:pyin 对 variance 链的克隆输出测 F0 轨道,
对比 clone_adv 与 clone_raw 相对原始人声旋律的偏离(音分,中位)。
pyin 对歌唱音频的周期检测优于 crepe(数据驱动语音模型)。
用法:python scripts/eval_melody_variance.py --tag e_full_umx
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, ".")
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from scripts.run_protected_eval import ROOT  # noqa: E402


def f0_pyin(path: Path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != 16000:
        w = librosa.resample(w, orig_sr=sr, target_sr=16000)
        sr = 16000
    f0, vflag, _ = librosa.pyin(w, fmin=60, fmax=800, sr=sr, frame_length=1024)
    f0 = np.nan_to_num(f0, nan=0.0)
    cents = np.where(f0 > 0, 1200 * np.log2(np.maximum(f0, 1e-6)), 0.0)
    return cents, vflag.astype(bool)


def dev_vs(truth_c, truth_v, c, v):
    n = min(len(truth_c), len(c))
    m = truth_v[:n] & v[:n] & (truth_c[:n] > 0) & (c[:n] > 0)
    if m.sum() < 20:
        return None
    d = np.abs(c[:n][m] - truth_c[:n][m])
    return float(np.median(d))


def collect(exp: Path, tc, tv):
    out = {}
    for side in ("raw", "adv"):
        devs = []
        i = 0
        while (exp / f"var_{side}_{i}").exists():
            conv = sorted((exp / f"var_{side}_{i}" / "converted").glob("*.wav"))
            if conv:
                c, v = f0_pyin(conv[0])
                d = dev_vs(tc, tv, c, v)
                if d is not None:
                    devs.append(d)
            i += 1
        out[side] = devs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    exp = ROOT / "experiments/main" / args.tag
    res = json.loads((exp / "result.json").read_text())
    truth_p = ROOT / "experiments/baseline/clips" / res["clip"].replace("_mix.wav", "_voc.wav")
    tc, tv = f0_pyin(truth_p)
    rows = collect(exp, tc, tv)
    out = {"tag": args.tag}
    for side, v in rows.items():
        out[f"melody_dev_{side}"] = [round(x, 1) for x in v]
        if len(v) > 1:
            out[f"melody_dev_{side}_mean±std"] = [round(st.mean(v), 1),
                                                  round(st.stdev(v), 1)]
    (exp / "melody_variance.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
