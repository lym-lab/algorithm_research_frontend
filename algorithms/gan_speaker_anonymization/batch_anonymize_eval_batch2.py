import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import soundfile as sf

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from inference.anonymization import InferenceAnonymizer
from inference.asr import InferenceASR
from inference.tts import InferenceTTS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", default="results/eval_batch/candidate_flacs_batch2.txt")
    parser.add_argument("--out", default="results/eval_batch_batch2")
    parser.add_argument("--speakers", type=int, default=10)
    parser.add_argument("--utts-per-speaker", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def read_reference_text(flac: Path) -> str:
    trans = flac.parent / f"{flac.parts[-3]}-{flac.parts[-2]}.trans.txt"
    utt_id = flac.stem
    if not trans.exists():
        return ""
    for line in trans.read_text(encoding="utf-8").splitlines():
        if line.startswith(utt_id + " "):
            return line.split(" ", 1)[1].strip()
    return ""


def select_flacs(flac_paths, speakers, utts_per_speaker, limit):
    by_speaker = {}
    for path in sorted(flac_paths):
        speaker = path.parts[-3]
        by_speaker.setdefault(speaker, []).append(path)

    selected = []
    for speaker, files in sorted(by_speaker.items()):
        if len(selected) // utts_per_speaker >= speakers:
            break
        selected.extend(files[:utts_per_speaker])

    if limit:
        selected = selected[:limit]
    return selected


def write_kaldi(data_dir: Path, wav_path: Path, utt_id: str, speaker: str):
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "wav.scp").write_text(f"{utt_id} {wav_path}\n", encoding="utf-8")
    (data_dir / "utt2spk").write_text(f"{utt_id} {speaker}\n", encoding="utf-8")
    (data_dir / "spk2gender").write_text(f"{speaker} f\n", encoding="utf-8")


def audio_info(path: Path):
    info = sf.info(path)
    return {
        "sample_rate": info.samplerate,
        "channels": info.channels,
        "duration_s": round(info.frames / info.samplerate, 6),
        "size_bytes": path.stat().st_size,
    }


def main():
    args = parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    list_path = ROOT / args.list
    if list_path.exists():
        flac_paths = [ROOT / line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        flac_paths = sorted((ROOT / "data/externals/LibriSpeech/dev-clean").rglob("*.flac"))

    selected = select_flacs(flac_paths, args.speakers, args.utts_per_speaker, args.limit)
    list_path.parent.mkdir(parents=True, exist_ok=True)
    list_path.write_text("\n".join(str(p) for p in selected) + "\n", encoding="utf-8")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT / "data" / "eval_batch"
    models_dir = ROOT / "models"
    vectors_dir = ROOT / "original_speaker_embeddings"
    anon_results_dir = ROOT / "results" / "speaker_embeddings" / "gan"
    asr_results_dir = ROOT / "results" / "transcription" / "asr_improved_tts-phn_en"
    tts_results_dir = ROOT / "results" / "speech" / "eval_batch_batch2"

    anonymizer = InferenceAnonymizer(
        model_name="gan",
        data_dir=data_dir,
        vectors_dir=vectors_dir,
        results_dir=anon_results_dir,
        model_dir=models_dir,
        device=device,
    )
    asr = InferenceASR(
        model_name="asr_improved_tts-phn_en.zip",
        results_dir=asr_results_dir,
        data_dir=data_dir,
        model_dir=models_dir,
        device=device,
    )
    tts = InferenceTTS(
        hifigan_model_name="best.pt",
        fastspeech_model_name="trained_on_ground_truth_phonemes.pt",
        model_dir=models_dir,
        results_dir=tts_results_dir,
        device=device,
        data_dir=data_dir,
        output_sr=48000,
    )

    records = []
    for index, flac in enumerate(selected, start=1):
        utt_id = flac.stem
        speaker = flac.parts[-3]
        dataset = f"eval_{utt_id}"
        sample_dir = data_dir / dataset
        original_wav = sample_dir / "input.wav"

        sample_dir.mkdir(parents=True, exist_ok=True)
        if not original_wav.exists():
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", str(flac),
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                    str(original_wav),
                ],
                check=True,
            )

        write_kaldi(sample_dir, original_wav, utt_id, speaker)
        reference_text = read_reference_text(flac)

        anon_embeddings, _ = anonymizer.anonymize_embeddings(dataset=dataset, emb_level="spk")
        texts, utt2spk, _ = asr.recognize_speech(dataset=dataset)
        wav_scp, _ = tts.read_texts(
            dataset=dataset,
            texts=texts,
            anon_embeddings=anon_embeddings,
            utt2spk=utt2spk,
            force_compute=True,
            text_is_phonemes=True,
            save_wav=True,
        )

        output_wav = Path(wav_scp[utt_id])
        record = {
            "index": index,
            "utterance_id": utt_id,
            "speaker_id": speaker,
            "flac_path": str(flac.relative_to(ROOT)),
            "original_wav": str(original_wav.relative_to(ROOT)),
            "anonymized_wav": str(output_wav.relative_to(ROOT)),
            "reference_text": reference_text,
            "asr_phonemes": texts.get(utt_id, ""),
            "original_audio": audio_info(original_wav),
            "anonymized_audio": audio_info(output_wav),
        }
        records.append(record)
        print(f"[{index}/{len(selected)}] {utt_id} done")

    manifest = out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "sample_count": len(records),
        "speaker_count": len({r["speaker_id"] for r in records}),
        "failed_count": 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] {manifest}")


if __name__ == "__main__":
    main()
