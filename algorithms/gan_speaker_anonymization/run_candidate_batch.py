import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import soundfile as sf
import huggingface_hub as hf

_orig_cached_download = hf.cached_download


def cached_download_compat(url, use_auth_token=None, **kwargs):
    return _orig_cached_download(url, token=use_auth_token, **kwargs)


hf.cached_download = cached_download_compat

from inference.anonymization import InferenceAnonymizer
from inference.asr import InferenceASR
from inference.tts import InferenceTTS
from anonymization.speaker_embeddings import SpeakerEmbeddings

import librosa
import librosa.display
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CANDIDATE_DIR = ROOT / "Voice-Privacy-Challenge-2020" / "nii_scripts" / "waveform-modeling" / "DATA" / "wav32k"
DATA_ROOT = ROOT / "data" / "candidates"
VECTORS_DIR = ROOT / "original_speaker_embeddings"
ANON_RESULTS_DIR = ROOT / "results" / "speaker_embeddings" / "gan"
ASR_RESULTS_DIR = ROOT / "results" / "transcription" / "asr_improved_tts-phn_en"
TTS_RESULTS_DIR = ROOT / "results" / "speech" / "candidates"
CHECK_DIR = ROOT / "data" / "candidate_output_check"
FIGURE_DIR = ROOT / "results" / "figures" / "candidates"
SUMMARY_JSON = ROOT / "results" / "candidate_summary.json"
SUMMARY_MD = ROOT / "results" / "candidate_summary.md"
SUMMARY_CSV = ROOT / "results" / "candidate_summary.csv"

DEFAULT_CANDIDATES = [
    "arctic_a0002",
    "arctic_a0003",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run anonymization on candidate audio files.")
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=[],
        help="ARCTIC candidate names without .wav suffix.",
    )
    parser.add_argument(
        "--audios",
        nargs="+",
        default=[],
        help="Explicit audio file paths (.wav or .flac).",
    )
    return parser.parse_args()


def write_kaldi_file(path: Path, content: str):
    path.write_text(content, encoding="utf-8")


def prepare_dataset(candidate: str, source_path: Path = None) -> Path:
    if source_path is None:
        source_path = CANDIDATE_DIR / f"{candidate}.wav"
    source_path = source_path.resolve()

    if not source_path.exists():
        raise FileNotFoundError(f"candidate audio not found: {source_path}")

    dataset_dir = DATA_ROOT / candidate
    dataset_dir.mkdir(parents=True, exist_ok=True)
    wav_path = dataset_dir / "utt1.wav"

    if not wav_path.exists():
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(source_path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    write_kaldi_file(dataset_dir / "wav.scp", f"utt1 {wav_path}\n")
    write_kaldi_file(dataset_dir / "utt2spk", "utt1 spk1\n")
    write_kaldi_file(dataset_dir / "spk2gender", "spk1 f\n")

    return dataset_dir


def load_embedding(emb_dir: Path, speaker: str = "spk1"):
    embeddings = SpeakerEmbeddings(
        vec_type="ecapa+xvector",
        emb_level="spk",
        device=DEVICE,
    )
    embeddings.load_vectors(emb_dir)
    return embeddings.get_embedding_for_speaker(speaker)


def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def audio_info(path: Path) -> dict:
    info = sf.info(path)
    return {
        "path": str(path.relative_to(ROOT)),
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration_s": round(info.frames / info.samplerate, 6),
        "size_bytes": path.stat().st_size,
    }


def plot_case(candidate: str, source_wav: Path, output_wav: Path):
    source_y, source_sr = librosa.load(source_wav, sr=None)
    output_y, output_sr = librosa.load(output_wav, sr=None)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(np.arange(len(source_y)) / source_sr, source_y, linewidth=0.8)
    axes[0, 0].set_title(f"{candidate} original waveform")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(alpha=0.2)

    source_mel = librosa.feature.melspectrogram(y=source_y, sr=source_sr, n_mels=80)
    source_mel_db = librosa.power_to_db(source_mel, ref=np.max)
    source_image = librosa.display.specshow(
        source_mel_db,
        sr=source_sr,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 0],
    )
    axes[1, 0].set_title(f"{candidate} original mel spectrogram")
    fig.colorbar(source_image, ax=axes[1, 0], format="%+2.0f dB")

    axes[0, 1].plot(np.arange(len(output_y)) / output_sr, output_y, linewidth=0.8)
    axes[0, 1].set_title(f"{candidate} anonymized waveform")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].grid(alpha=0.2)

    output_mel = librosa.feature.melspectrogram(y=output_y, sr=output_sr, n_mels=80)
    output_mel_db = librosa.power_to_db(output_mel, ref=np.max)
    output_image = librosa.display.specshow(
        output_mel_db,
        sr=output_sr,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 1],
    )
    axes[1, 1].set_title(f"{candidate} anonymized mel spectrogram")
    fig.colorbar(output_image, ax=axes[1, 1], format="%+2.0f dB")

    plt.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure_path = FIGURE_DIR / f"{candidate}_case.png"
    fig.savefig(figure_path, dpi=150)
    plt.close(fig)

    return figure_path


def prepare_output_check(candidate: str, output_wav: Path) -> Path:
    check_dir = CHECK_DIR / candidate
    check_dir.mkdir(parents=True, exist_ok=True)
    check_wav = check_dir / "utt1.wav"
    shutil.copy2(output_wav, check_wav)

    write_kaldi_file(check_dir / "wav.scp", f"utt1 {check_wav}\n")
    write_kaldi_file(check_dir / "utt2spk", "utt1 spk1\n")
    write_kaldi_file(check_dir / "spk2gender", "spk1 f\n")

    return check_dir


def write_summary(records: list):
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Candidate anonymization summary",
        "",
        "| Candidate | ASR phonemes | Original duration | Output duration | Source-target | Source-output | Target-output | Figure |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    for record in records:
        lines.append(
            "| {candidate} | `{phonemes}` | {orig_dur:.3f} | {out_dur:.3f} | {st:.6f} | {so:.6f} | {to:.6f} | {figure} |".format(
                candidate=record["candidate"],
                phonemes=record["asr_phonemes"],
                orig_dur=record["original_audio"]["duration_s"],
                out_dur=record["anonymized_audio"]["duration_s"],
                st=record["similarities"]["source_vs_target"],
                so=record["similarities"]["source_vs_output"],
                to=record["similarities"]["target_vs_output"],
                figure=record["figure_path"],
            )
        )

    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    csv_lines = [
        "candidate,asr_phonemes,original_duration_s,output_duration_s,source_vs_target,source_vs_output,target_vs_output,figure_path",
    ]
    for record in records:
        csv_lines.append(
            f"{record['candidate']},"
            f"{record['asr_phonemes'].replace(',', ';')},"
            f"{record['original_audio']['duration_s']},"
            f"{record['anonymized_audio']['duration_s']},"
            f"{record['similarities']['source_vs_target']},"
            f"{record['similarities']['source_vs_output']},"
            f"{record['similarities']['target_vs_output']},"
            f"{record['figure_path']}"
        )
    SUMMARY_CSV.write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


def main():
    global DEVICE
    args = parse_args()
    DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    anonymizer = InferenceAnonymizer(
        model_name="gan",
        data_dir=DATA_ROOT,
        vectors_dir=VECTORS_DIR,
        results_dir=ANON_RESULTS_DIR,
        model_dir=ROOT / "models",
        device=DEVICE,
    )

    asr = InferenceASR(
        model_name="asr_improved_tts-phn_en.zip",
        results_dir=ASR_RESULTS_DIR,
        data_dir=DATA_ROOT,
        model_dir=ROOT / "models",
        device=DEVICE,
    )

    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=ROOT / "models",
        results_dir=TTS_RESULTS_DIR,
        device=DEVICE,
        data_dir=DATA_ROOT,
        output_sr=48000,
    )

    records = []
    jobs = []

    for candidate in args.candidates:
        jobs.append((candidate, CANDIDATE_DIR / f"{candidate}.wav"))

    for audio_path in args.audios:
        audio_path = Path(audio_path).resolve()
        jobs.append((audio_path.stem, audio_path))

    for candidate, source_path in jobs:
        print(f"\n=== Processing {candidate} ===")
        prepare_dataset(candidate, source_path)

        anon_embeddings, _ = anonymizer.anonymize_embeddings(
            dataset=candidate,
            emb_level="spk",
        )

        texts, utt2spk, _ = asr.recognize_speech(dataset=candidate)

        wav_scp, _ = tts.read_texts(
            dataset=candidate,
            texts=texts,
            anon_embeddings=anon_embeddings,
            utt2spk=utt2spk,
            force_compute=True,
            text_is_phonemes=True,
            save_wav=True,
        )

        output_wav = Path(wav_scp["utt1"])
        source_wav = DATA_ROOT / candidate / "utt1.wav"

        source_dir = VECTORS_DIR / candidate / "spk_level_ecapa+xvector"
        target_dir = ANON_RESULTS_DIR / candidate
        source_vector = load_embedding(source_dir)
        target_vector = load_embedding(target_dir)

        check_dir = prepare_output_check(candidate, output_wav)
        output_embeddings = SpeakerEmbeddings(
            vec_type="ecapa+xvector",
            emb_level="spk",
            device=DEVICE,
        )
        output_embeddings.extract_vectors_from_audio(
            check_dir,
            model_path=ROOT / "pretrained_models",
        )
        output_vector = output_embeddings.get_embedding_for_speaker("spk1")

        figure_path = plot_case(candidate, source_wav, output_wav)
        phonemes = texts.get("utt1", "")

        record = {
            "candidate": candidate,
            "asr_phonemes": phonemes,
            "original_audio": audio_info(source_wav),
            "anonymized_audio": audio_info(output_wav),
            "similarities": {
                "source_vs_target": round(cosine_similarity(source_vector, target_vector), 6),
                "source_vs_output": round(cosine_similarity(source_vector, output_vector), 6),
                "target_vs_output": round(cosine_similarity(target_vector, output_vector), 6),
            },
            "threshold": {
                "code_rule": "accept GAN target when cosine similarity < 0.7",
                "source_vs_target_accepted": cosine_similarity(source_vector, target_vector) < 0.7,
            },
            "figure_path": str(figure_path.relative_to(ROOT)),
            "limitations": [
                "One utterance per speaker; this is a demo sanity check, not a formal EER/WER/GVD/MOS evaluation.",
                "No large-scale speaker verification set or subjective MOS listening test has been collected.",
            ],
        }
        records.append(record)

        print(f"processed {candidate}: {record['similarities']}")

    write_summary(records)
    print(f"\nsummary json: {SUMMARY_JSON}")
    print(f"summary markdown: {SUMMARY_MD}")
    print(f"summary csv: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()
