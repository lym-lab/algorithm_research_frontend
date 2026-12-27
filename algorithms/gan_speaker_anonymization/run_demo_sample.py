import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
import huggingface_hub as hf

_orig_cached_download = hf.cached_download


def cached_download_compat(url, use_auth_token=None, **kwargs):
    return _orig_cached_download(url, token=use_auth_token, **kwargs)


hf.cached_download = cached_download_compat

from inference.anonymization import InferenceAnonymizer
from inference.asr import InferenceASR
from inference.tts import InferenceTTS


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = "english_test"

    anonymizer = InferenceAnonymizer(
        model_name="gan",
        data_dir=Path("data/sample"),
        vectors_dir=Path("original_speaker_embeddings"),
        results_dir=Path("results/speaker_embeddings/gan"),
        model_dir=Path("models"),
        device=device,
    )

    anon_embeddings, _ = anonymizer.anonymize_embeddings(
        dataset=dataset,
        emb_level="spk",
    )

    asr = InferenceASR(
        model_name="asr_improved_tts-phn_en.zip",
        results_dir=Path("results/transcription/asr_improved_tts-phn_en"),
        data_dir=Path("data/sample"),
        model_dir=Path("models"),
        device=device,
    )

    texts, utt2spk, _ = asr.recognize_speech(dataset=dataset)

    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=Path("models"),
        results_dir=Path("results/speech/tts_demo"),
        device=device,
        data_dir=Path("data/sample"),
        output_sr=48000,
    )

    wav_scp, _ = tts.read_texts(
        dataset=dataset,
        texts=texts,
        anon_embeddings=anon_embeddings,
        utt2spk=utt2spk,
        force_compute=False,
        text_is_phonemes=True,
        save_wav=True,
    )

    print("demo done")
    for utt, wav_path in wav_scp.items():
        path = Path(wav_path)
        print(utt, path.exists(), path.stat().st_size if path.exists() else "missing")


if __name__ == "__main__":
    main()
