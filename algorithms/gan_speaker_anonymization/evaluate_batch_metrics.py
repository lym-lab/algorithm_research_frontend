import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import resampy
import soundfile as sf
from espnet2.bin.asr_inference import Speech2Text
from espnet_model_zoo.downloader import ModelDownloader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from anonymization.speaker_embeddings import SpeakerEmbeddings


def normalize_words(text: str):
    return re.findall(r"[a-z']+", text.lower())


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


def audio_metrics(path: Path):
    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.asarray(wav, dtype=np.float32)
    return {
        "duration_s": round(len(wav) / sr, 6),
        "rms": float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0,
        "peak": float(np.max(np.abs(wav))) if len(wav) else 0.0,
        "sample_rate": sr,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="results/eval_batch/manifest.jsonl")
    parser.add_argument("--out", default="results/eval_batch")
    args = parser.parse_args()

    manifest = ROOT / args.manifest
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    d = ModelDownloader()
    asr_model = ROOT / "models" / "asr" / "asr_improved_tts-phn_en.zip"
    speech2text = Speech2Text(
        **d.download_and_unpack(str(asr_model)),
        device=str(device),
        minlenratio=0.0,
        maxlenratio=0.0,
        ctc_weight=0.2,
        beam_size=15,
        batch_size=1,
        nbest=1,
    )

    results = []
    for record in records:
        original_path = ROOT / record["original_wav"]
        anonymized_path = ROOT / record["anonymized_wav"]

        original = audio_metrics(original_path)
        anonymized = audio_metrics(anonymized_path)

        # Re-run ASR on anonymized output for proxy WER.
        wav, sr = sf.read(anonymized_path)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)

        if sr != 16000:
            wav = resampy.resample(wav, sr, 16000)

        speech = torch.tensor(wav).to(torch.device("cpu"))
        hyp = speech2text(speech)[0][0]

        ref_words = normalize_words(record["reference_text"])
        hyp_words = normalize_words(hyp)
        ref_chars = list(record["reference_text"].lower())
        hyp_chars = list(hyp.lower())

        # Extract original and anonymized utterance-level vectors.
        orig_dir = ROOT / "data" / "eval_batch" / f"eval_{record['utterance_id']}"
        anon_temp_dir = out_dir / "anon_vector_tmp" / record["utterance_id"]
        anon_temp_dir.mkdir(parents=True, exist_ok=True)
        (anon_temp_dir / "wav.scp").write_text(
            f"utt1 {anonymized_path}\n",
            encoding="utf-8"
        )
        (anon_temp_dir / "utt2spk").write_text(
            "utt1 spk1\n",
            encoding="utf-8"
        )
        (anon_temp_dir / "spk2gender").write_text(
            "spk1 f\n",
            encoding="utf-8"
        )

        orig_vec = SpeakerEmbeddings(
            vec_type="ecapa+xvector",
            emb_level="utt",
            device=device
        )
        orig_vec.extract_vectors_from_audio(orig_dir)

        anon_vec_model = SpeakerEmbeddings(
            vec_type="ecapa+xvector",
            emb_level="utt",
            device=device
        )
        anon_vec_model.extract_vectors_from_audio(anon_temp_dir)

        orig_vec = orig_vec.speaker_vectors[0]
        anon_vec = anon_vec_model.speaker_vectors[0]
        cos_sim = F.cosine_similarity(
            orig_vec.unsqueeze(0),
            anon_vec.unsqueeze(0)
        ).item()

        result = {
            **record,
            "original_metrics": original,
            "anonymized_metrics": anonymized,
            "asr_hypothesis": hyp,
            "word_count": len(ref_words),
            "word_edit_distance": levenshtein(ref_words, hyp_words),
            "word_wer_proxy": round(
                levenshtein(ref_words, hyp_words) / max(len(ref_words), 1),
                4
            ),
            "char_count": len(ref_chars),
            "char_edit_distance": levenshtein(ref_chars, hyp_chars),
            "char_cer_proxy": round(
                levenshtein(ref_chars, hyp_chars) / max(len(ref_chars), 1),
                4
            ),
            "source_anon_cosine_similarity": round(cos_sim, 6),
            "source_anon_cosine_distance": round(1 - cos_sim, 6),
        }
        results.append(result)
        print(
            f"[METRIC] {record['utterance_id']} "
            f"WER proxy={result['word_wer_proxy']} "
            f"sim={cos_sim:.6f}"
        )

    wer_values = [r["word_wer_proxy"] for r in results]
    cer_values = [r["char_cer_proxy"] for r in results]
    sim_values = [r["source_anon_cosine_similarity"] for r in results]
    dist_values = [r["source_anon_cosine_distance"] for r in results]

    summary = {
        "sample_count": len(results),
        "speaker_count": len({r["speaker_id"] for r in results}),
        "avg_word_wer_proxy": round(float(np.mean(wer_values)), 4) if wer_values else None,
        "avg_char_cer_proxy": round(float(np.mean(cer_values)), 4) if cer_values else None,
        "avg_source_anon_cosine_similarity": round(float(np.mean(sim_values)), 6) if sim_values else None,
        "avg_source_anon_cosine_distance": round(float(np.mean(dist_values)), 6) if dist_values else None,
    }

    (out_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"[SAVED] {out_dir / 'metrics.jsonl'}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
