#!/usr/bin/env python
"""从 HF 版 LibriSpeech test-clean parquet 构建测试集（完整语句，不裁剪）。

与原 build_from_hf.py 的区别：不再裁到 4s，保留整句音频，使 reference
（官方人工转写）与音频内容完全对应，WER 才有意义。

产物（experiments/metrics/）：
  test_waves/spk{spk}_{i}.wav         (44.1kHz 单声道，整句)
  test_set.csv                        (utt_id, speaker_id, orig_utt_id, src_wav_path, ref_text, duration)
  official_transcripts.csv            (utt_id, orig_utt_id, ref_text)
"""
import csv
import io
import os
import sys

import librosa
import pyarrow.parquet as pq
import soundfile as sf

SPEAKERS = ["1089", "121", "237", "260", "908", "1221", "1284", "1580"]
OUT_DIR = "experiments/metrics/test_waves"
METRIC_DIR = "experiments/metrics"
TARGET_SR = 44100
N_PER_SPEAKER = 2


def main():
    parquet_path = sys.argv[1] if len(sys.argv) > 1 else "/root/data/test.parquet"
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(METRIC_DIR, exist_ok=True)

    table = pq.read_table(parquet_path, columns=["speaker_id", "id", "text", "audio"])
    wanted = {int(s) for s in SPEAKERS}
    by_spk = {int(s): [] for s in SPEAKERS}
    for row in table.to_pylist():
        spk = int(row["speaker_id"])
        if spk in wanted:
            by_spk[spk].append(row)

    rows = []
    for spk in SPEAKERS:
        lst = sorted(by_spk[int(spk)], key=lambda r: r["id"])
        if len(lst) < N_PER_SPEAKER:
            print("[ERROR] speaker %s only %d utts" % (spk, len(lst)))
            continue
        for i in range(N_PER_SPEAKER):
            r = lst[i]
            orig_id = r["id"]
            text = (r["text"] or "").strip()
            wav, _ = librosa.load(io.BytesIO(r["audio"]["bytes"]), sr=TARGET_SR, mono=True)
            utt_id = "spk%s_%d" % (spk, i)
            out = os.path.join(OUT_DIR, utt_id + ".wav")
            sf.write(out, wav, TARGET_SR)
            dur = len(wav) / TARGET_SR
            rows.append((utt_id, "spk%s" % spk, orig_id, out, text, "%.3f" % dur))
            print("  %s <- %s  dur=%.2fs | %s" % (utt_id, orig_id, dur, text[:50]))

    with open(os.path.join(METRIC_DIR, "test_set.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "speaker_id", "orig_utt_id", "src_wav_path", "ref_text", "duration"])
        w.writerows(rows)
    with open(os.path.join(METRIC_DIR, "official_transcripts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "orig_utt_id", "ref_text"])
        for utt_id, _spk, orig_id, _out, text, _d in rows:
            w.writerow([utt_id, orig_id, text])

    print("DONE: %d utterances (full length) written" % len(rows))


if __name__ == "__main__":
    main()
