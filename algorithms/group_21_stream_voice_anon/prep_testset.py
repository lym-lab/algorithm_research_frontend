#!/usr/bin/env python
"""核心任务四 · Step 1：自建 mini 测试集（保留 LibriSpeech 原始文件名 + 官方转写）。

从 LibriSpeech test-clean 选 8 个说话人，每人 2 条（前 4 秒），
转成 44.1kHz wav，输出 test_set.csv；同时解析官方 .trans.txt，
把每条音频对应的**人工转写**写入 official_transcripts.csv，
供 metrics_wer.py 作为真实 WER 的 reference（不再用 Whisper 转写源音频当 reference）。

注意：测试集说话人不包含参考说话人 trump（trump 仅作参考），避免“自转换”。

输出（experiments/metrics/）：
  test_set.csv             列: utt_id, speaker_id, orig_utt_id, src_wav_path, ref_text
  official_transcripts.csv 列: utt_id, orig_utt_id, ref_text

用法（仓库根目录，需本机有 LibriSpeech test-clean）:
  DATA_DIR=/path/to/LibriSpeech/test-clean python prep_testset.py
"""
import csv
import glob
import os
from pathlib import Path

import librosa
import soundfile as sf

SPEAKERS = ["1089", "121", "237", "260", "908", "1221", "1284", "1580"]
# LibriSpeech test-clean 根目录（可用环境变量覆盖）
DATA = os.environ.get("DATA_DIR", "/root/autodl-tmp/data/LibriSpeech/test-clean")
OUT_DIR = "experiments/metrics/test_waves"
METRIC_DIR = "experiments/metrics"
TARGET_SR = 44100
CROP = 4.0
N_PER_SPEAKER = 2


def load_transcripts(chapter_dir: str) -> dict:
    """解析某章节目的 .trans.txt，返回 {utt_id: text}。

    LibriSpeech 的 .trans.txt 每行格式：<utt_id>\t<TRANSCRIPT TEXT>（大写、含标点）。
    文件名形如 1089-134686.trans.txt，位于 DATA/1089/134686/ 下。
    """
    mapping = {}
    for tf in glob.glob(os.path.join(chapter_dir, "*.trans.txt")):
        with open(tf, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                parts = line.split(" ", 1)
                if len(parts) == 2:
                    mapping[parts[0]] = parts[1].strip()
    return mapping


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(METRIC_DIR, exist_ok=True)
    rows = []
    for spk in SPEAKERS:
        files = sorted(glob.glob(f"{DATA}/{spk}/*/*.flac"))
        if len(files) < N_PER_SPEAKER:
            raise RuntimeError(f"speaker {spk} only has {len(files)} flac files under {DATA}")
        for i in range(N_PER_SPEAKER):
            f = files[i]
            orig_id = Path(f).stem                      # 例如 1089-134686-0000
            chapter_dir = os.path.dirname(f)
            trans = load_transcripts(chapter_dir).get(orig_id, "")

            wav, _ = librosa.load(f, sr=TARGET_SR)
            wav = wav[: int(CROP * TARGET_SR)]
            utt_id = f"spk{spk}_{i}"
            out = os.path.join(OUT_DIR, f"{utt_id}.wav")
            sf.write(out, wav, TARGET_SR)
            rows.append((utt_id, f"spk{spk}", orig_id, out, trans))

    with open(os.path.join(METRIC_DIR, "test_set.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "speaker_id", "orig_utt_id", "src_wav_path", "ref_text"])
        w.writerows(rows)

    with open(os.path.join(METRIC_DIR, "official_transcripts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "orig_utt_id", "ref_text"])
        for utt_id, _spk, orig_id, _out, trans in rows:
            w.writerow([utt_id, orig_id, trans])

    missing = [r[0] for r in rows if not r[4]]
    print(f"DONE: {len(rows)} utterances from {len(SPEAKERS)} speakers")
    if missing:
        print(f"[WARN] {len(missing)} utterances missing official transcript: {missing}")
    for r in rows:
        print(" ", r[0], r[2], "|", r[4][:50])


if __name__ == "__main__":
    main()
