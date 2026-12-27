import json
import re
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    ROOT / 'results/eval_batch/manifest.jsonl',
    ROOT / 'results/eval_batch_batch2/manifest.jsonl',
]
OUT_DIR = ROOT / 'results/eval_batch_all12'
MODEL_NAME = 'openai/whisper-tiny'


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


def align_counts(ref, hyp):
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=int)
    for i in range(1, n + 1):
        dp[i, 0] = i
    for j in range(1, m + 1):
        dp[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )

    i, j = n, m
    substitutions = deletions = insertions = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def main():
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    processor = WhisperProcessor.from_pretrained(MODEL_NAME)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)

    records = []
    for manifest in MANIFESTS:
        if not manifest.exists():
            continue
        for line in manifest.read_text(encoding='utf-8').splitlines():
            if line.strip():
                records.append(json.loads(line))

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    total_errors = 0
    total_words = 0

    for record in records:
        audio_path = ROOT / record['anonymized_wav']
        speech, sr = librosa.load(str(audio_path), sr=16000)
        inputs = processor(
            speech,
            sampling_rate=16000,
            return_tensors='pt'
        ).to(device)

        predicted_ids = model.generate(
            inputs.input_features,
            language='en',
            task='transcribe'
        )
        hyp = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()

        ref_words = normalize_words(record['reference_text'])
        hyp_words = normalize_words(hyp)
        distance = levenshtein(ref_words, hyp_words)
        s, d, i = align_counts(ref_words, hyp_words)
        wer = round(distance / max(len(ref_words), 1), 4)

        total_errors += distance
        total_words += len(ref_words)

        result = {
            'utterance_id': record['utterance_id'],
            'speaker_id': record['speaker_id'],
            'reference_text': record['reference_text'],
            'whisper_hypothesis': hyp,
            'ref_words': ref_words,
            'hyp_words': hyp_words,
            'word_count': len(ref_words),
            'substitutions': s,
            'deletions': d,
            'insertions': i,
            'word_edit_distance': distance,
            'wer': wer,
            'anonymized_wav': record['anonymized_wav'],
        }
        results.append(result)
        print(f"[WER] {record['utterance_id']} WER={wer:.4f} HYP={hyp}")

    summary = {
        'sample_count': len(results),
        'total_reference_words': total_words,
        'total_edit_distance': total_errors,
        'global_wer': round(total_errors / max(total_words, 1), 4),
        'mean_sample_wer': round(float(np.mean([r['wer'] for r in results])), 4) if results else None,
        'asr_model': MODEL_NAME,
        'note': 'Whisper tiny English word-level ASR hypothesis; REF uses LibriSpeech official transcription.'
    }

    (OUT_DIR / 'wer_whisper_results.jsonl').write_text(
        '\n'.join(json.dumps(r, ensure_ascii=False) for r in results) + '\n',
        encoding='utf-8'
    )
    (OUT_DIR / 'wer_whisper_summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
