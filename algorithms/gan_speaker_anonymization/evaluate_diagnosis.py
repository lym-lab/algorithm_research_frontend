import csv
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import resampy
import soundfile as sf
import torch
from espnet2.bin.asr_inference import Speech2Text
from espnet_model_zoo.downloader import ModelDownloader

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ASR_MODEL = ROOT / "models" / "asr" / "asr_improved_tts-phn_en.zip"
OUT_JSON = ROOT / "results" / "utility_eval" / "diagnosis_utility.json"
OUT_CSV = ROOT / "results" / "utility_eval" / "diagnosis_utility.csv"

REFERENCE = {
    "plain_phrase": "The quick brown fox jumps over the lazy dog.",
    "espeak_phones_phrase": "The quick brown fox jumps over the lazy dog.",
    "default_phrase": "The quick brown fox jumps over the lazy dog.",
    "anon_l2": "The quick brown fox jumps over the lazy dog.",
    "anon_zscore": "The quick brown fox jumps over the lazy dog.",
    "anon_half_l2": "The quick brown fox jumps over the lazy dog.",
    "original_l2": "The quick brown fox jumps over the lazy dog.",
    "original_zscore": "The quick brown fox jumps over the lazy dog.",
    "original_half_l2": "The quick brown fox jumps over the lazy dog.",
    "hello_plain": "Hello world.",
    "jes_phoneme": "YES",
}

SCAN_DIRS = [
    ROOT / "results" / "diagnosis_baseline",
    ROOT / "results" / "diagnosis_scale",
]


def levenshtein(a, b):
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i]
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[m]


def normalize_words(text):
    return re.findall(r"[a-z']+", text.lower())


def normalize_chars(text):
    return re.findall(r"[a-z']", text.lower())


def audio_metrics(wav, sr):
    wav = np.asarray(wav, dtype=np.float32)
    return {
        "duration_s": round(len(wav) / sr, 6),
        "rms": float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0,
        "peak": float(np.max(np.abs(wav))) if len(wav) else 0.0,
        "sample_rate": sr,
    }


def main():
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    d = ModelDownloader()
    speech2text = Speech2Text(
        **d.download_and_unpack(str(ASR_MODEL)),
        device=str(DEVICE),
        minlenratio=0.0,
        maxlenratio=0.0,
        ctc_weight=0.2,
        beam_size=15,
        batch_size=1,
        nbest=1,
    )

    records = []
    wav_files = sorted(p for directory in SCAN_DIRS if directory.exists() for p in directory.glob("*.wav"))

    for wav_path in wav_files:
        name = wav_path.stem
        reference = REFERENCE.get(name, "")
        wav, sr = sf.read(wav_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav_16k = resampy.resample(wav, sr, 16000)
        speech = torch.tensor(wav_16k).to(torch.device("cpu"))
        nbests = speech2text(speech)
        hypothesis, *_ = nbests[0]

        ref_words = normalize_words(reference)
        hyp_words = normalize_words(hypothesis)
        ref_chars = normalize_chars(reference)
        hyp_chars = normalize_chars(hypothesis)

        records.append({
            "file": str(wav_path.relative_to(ROOT)),
            "name": name,
            "reference": reference,
            "asr_hypothesis": hypothesis,
            "word_edit_distance": levenshtein(ref_words, hyp_words),
            "word_count": len(ref_words),
            "word_wer_proxy": round(levenshtein(ref_words, hyp_words) / max(len(ref_words), 1), 4),
            "char_edit_distance": levenshtein(ref_chars, hyp_chars),
            "char_count": len(ref_chars),
            "char_cer_proxy": round(levenshtein(ref_chars, hyp_chars) / max(len(ref_chars), 1), 4),
            **audio_metrics(wav, sr),
        })
        print(f"[EVAL] {name}: ref={reference!r} asr={hypothesis!r}")

    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()) if records else [])
        writer.writeheader()
        writer.writerows(records)

    print(f"[SAVED] {OUT_JSON.relative_to(ROOT)}")
    print(f"[SAVED] {OUT_CSV.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
