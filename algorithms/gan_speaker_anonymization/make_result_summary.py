import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import soundfile as sf
import huggingface_hub as hf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

_orig_cached_download = hf.cached_download


def cached_download_compat(url, use_auth_token=None, **kwargs):
    return _orig_cached_download(url, token=use_auth_token, **kwargs)


hf.cached_download = cached_download_compat

from anonymization.speaker_embeddings import SpeakerEmbeddings

DATASET = "english_test"
UTT = "utt1"
SPEAKER = "spk1"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ORIGINAL_WAV = ROOT / "data/sample" / DATASET / f"{UTT}.wav"
ANONYMIZED_WAV = ROOT / "results/speech/tts_demo" / DATASET / f"{UTT}.wav"
ASR_TEXT = ROOT / "results/transcription/asr_improved_tts-phn_en" / DATASET / "text"
SOURCE_DIR = ROOT / "original_speaker_embeddings" / DATASET / "spk_level_ecapa+xvector"
TARGET_DIR = ROOT / "results/speaker_embeddings/gan" / DATASET
ANON_AUDIO_DIR = ROOT / "data/sample/anon_test"
OUTPUT_JSON = ROOT / "results" / f"{DATASET}_summary.json"
OUTPUT_MD = ROOT / "results" / f"{DATASET}_summary.md"


def cosine(a, b):
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def audio_info(path: Path):
    info = sf.info(path)
    return {
        "path": str(path.relative_to(ROOT)),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration_s": round(info.frames / info.samplerate, 6),
        "size_bytes": path.stat().st_size,
    }


def load_embedding(path: Path):
    embeddings = SpeakerEmbeddings(
        vec_type="ecapa+xvector",
        emb_level="spk",
        device=DEVICE,
    )
    embeddings.load_vectors(path)
    return embeddings.get_embedding_for_speaker(SPEAKER)


def main():
    source = load_embedding(SOURCE_DIR)
    target = load_embedding(TARGET_DIR)

    output_embeddings = SpeakerEmbeddings(
        vec_type="ecapa+xvector",
        emb_level="spk",
        device=DEVICE,
    )
    output_embeddings.extract_vectors_from_audio(
        ANON_AUDIO_DIR,
        model_path=ROOT / "pretrained_models",
    )
    output = output_embeddings.get_embedding_for_speaker(SPEAKER)

    asr_lines = ASR_TEXT.read_text(encoding="utf-8").strip().splitlines()
    asr_text = ""
    for line in asr_lines:
        parts = line.split(maxsplit=1)
        if parts and parts[0] == UTT:
            asr_text = parts[1] if len(parts) > 1 else ""
            break

    summary = {
        "dataset": DATASET,
        "utterance": UTT,
        "speaker": SPEAKER,
        "vector_dimension": source.shape[0],
        "asr_phonemes": asr_text,
        "original_audio": audio_info(ORIGINAL_WAV),
        "anonymized_audio": audio_info(ANONYMIZED_WAV),
        "similarities": {
            "source_vs_target": round(cosine(source, target), 6),
            "source_vs_output": round(cosine(source, output), 6),
            "target_vs_output": round(cosine(target, output), 6),
        },
        "threshold": {
            "code_rule": "accept GAN target when cosine similarity < 0.7",
            "source_vs_target_accepted": cosine(source, target) < 0.7,
        },
        "limitations": [
            "Single espeak-generated test utterance; not a real-speaker evaluation set.",
            "Cosine similarities are single-sample sanity checks, not formal EER.",
            "No subjective MOS or large-scale WER/EER evaluation has been collected.",
        ],
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md = f"""# {DATASET} single-sample summary

- Utterance: `{UTT}`
- Speaker: `{SPEAKER}`
- Vector dimension: `{source.shape[0]}`
- ASR phonemes: `{asr_text}`

## Audio

| Item | Sample rate | Channels | Duration (s) | Size (bytes) |
|---|---:|---:|---:|---:|
| Original | {summary['original_audio']['sample_rate']} | {summary['original_audio']['channels']} | {summary['original_audio']['duration_s']} | {summary['original_audio']['size_bytes']} |
| Anonymized | {summary['anonymized_audio']['sample_rate']} | {summary['anonymized_audio']['channels']} | {summary['anonymized_audio']['duration_s']} | {summary['anonymized_audio']['size_bytes']} |

## Cosine similarities

| Pair | Similarity |
|---|---:|
| Source vs GAN target | {summary['similarities']['source_vs_target']} |
| Source vs anonymized output | {summary['similarities']['source_vs_output']} |
| GAN target vs anonymized output | {summary['similarities']['target_vs_output']} |

## Limitations

{chr(10).join(f"- {item}" for item in summary['limitations'])}
"""
    OUTPUT_MD.write_text(md, encoding="utf-8")

    print(f"summary json: {OUTPUT_JSON}")
    print(f"summary markdown: {OUTPUT_MD}")
    print(json.dumps(summary["similarities"], indent=2))


if __name__ == "__main__":
    main()
