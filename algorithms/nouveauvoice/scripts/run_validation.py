from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.service import NouveauVoiceService


def normalize_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    return [word for word in text.split() if word]


def edit_distance(first: list[str], second: list[str]) -> int:
    previous = list(range(len(second) + 1))
    for row_index, first_word in enumerate(first, start=1):
        current = [row_index]
        for column_index, second_word in enumerate(second, start=1):
            insert = current[column_index - 1] + 1
            delete = previous[column_index] + 1
            replace = previous[column_index - 1] + (
                0 if first_word == second_word else 1
            )
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_words = normalize_words(reference)
    hypothesis_words = normalize_words(hypothesis)
    if not reference_words:
        return 0.0
    return float(
        edit_distance(reference_words, hypothesis_words)
        / len(reference_words)
    )


class EcapaScorer:
    def __init__(self, savedir: Path):
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy

        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(savedir),
            run_opts={"device": "cpu"},
            local_strategy=LocalStrategy.COPY_SKIP_CACHE,
        )
        for module in self.classifier.mods.modules():
            if hasattr(module, "padding_mode"):
                module.padding_mode = "constant"

    @torch.no_grad()
    def embedding(self, audio_path: str | Path) -> np.ndarray:
        waveform, sample_rate = torchaudio.load(str(audio_path))
        waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(
                waveform,
                sample_rate,
                16000,
            )
        embedding = self.classifier.encode_batch(waveform)
        return embedding.squeeze().detach().cpu().numpy().astype(np.float32)


class WhisperTranscriber:
    def __init__(self, model_path: Path):
        from transformers import pipeline

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=str(model_path),
            device=-1,
        )

    @torch.no_grad()
    def transcribe(self, audio_path: str | Path) -> str:
        waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        tensor = torch.from_numpy(waveform).unsqueeze(0)
        if sample_rate != 16000:
            tensor = torchaudio.functional.resample(
                tensor,
                sample_rate,
                16000,
            )
        waveform = tensor.squeeze(0).numpy()
        result = self.pipe(
            {"raw": waveform, "sampling_rate": 16000},
            generate_kwargs={"language": "en"},
        )
        return str(result["text"]).strip()


def cosine(first: np.ndarray, second: np.ndarray) -> float:
    first = first / max(float(np.linalg.norm(first)), 1e-12)
    second = second / max(float(np.linalg.norm(second)), 1e-12)
    return float(np.dot(first, second))


def write_markdown(payload: dict, path: Path) -> None:
    lines = [
        "# NouveauVoice 小规模实验验证",
        "",
        f"- 案例数：{len(payload['cases'])}",
        f"- 匿名强度：{payload['strengths']}",
        "- 独立说话人模型：SpeechBrain ECAPA-TDNN",
        "- 可懂度代理模型：Whisper tiny",
        "",
        "## 逐案例结果",
        "",
        "| 案例 | 强度 | CAM++ 余弦↓ | ECAPA 余弦↓ | 隐私间隔↑ | WER↓ | 转换秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["runs"]:
        lines.append(
            f"| {row['case_id']} | {row['strength']} | "
            f"{row['campplus_cosine']:.4f} | "
            f"{row['ecapa_cosine']:.4f} | "
            f"{row['privacy_gap_ecapa']:.4f} | "
            f"{row['wer']:.4f} | "
            f"{row['conversion_seconds']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 按强度汇总",
            "",
            "| 强度 | CAM++ 余弦↓ | ECAPA 余弦↓ | 隐私间隔↑ | WER↓ |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["summary"]:
        lines.append(
            f"| {row['strength']} | "
            f"{row['mean_campplus_cosine']:.4f} | "
            f"{row['mean_ecapa_cosine']:.4f} | "
            f"{row['mean_privacy_gap_ecapa']:.4f} | "
            f"{row['mean_wer']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 说明",
            "",
            "- CAM++ 是 NVAE 使用的说话人 embedding 空间指标。",
            "- ECAPA-TDNN 是额外的独立说话人验证模型，更接近论文的隐私评测思路。",
            "- Whisper tiny 用于检查匿名语音是否仍可转写；它是轻量可懂度代理，不是论文完整 WER 协议。",
            "- 这是 3 个案例的小规模验证，不计算论文级 EER，也不包含完整 1000 条语音评测。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "assets" / "cases" / "cases.json",
    )
    parser.add_argument(
        "--conditions",
        type=int,
        nargs="+",
        default=[0, 4, 8],
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "validation_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "validation",
    )
    parser.add_argument(
        "--whisper-model",
        type=Path,
        default=Path(r"E:\models\whisper-tiny"),
    )
    parser.add_argument(
        "--ecapa-dir",
        type=Path,
        default=Path(r"E:\models\spkrec-ecapa-voxceleb"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("initializing service...", flush=True)
    service = NouveauVoiceService(load_backend=True)
    print("initializing ECAPA and Whisper...", flush=True)
    ecapa = EcapaScorer(args.ecapa_dir)
    whisper = WhisperTranscriber(args.whisper_model)

    original_cache = {}
    for case in cases:
        path = case["audio_path"]
        original_ecapa = ecapa.embedding(path)
        original_text = whisper.transcribe(path)
        original_cache[case["case_id"]] = {
            "ecapa": original_ecapa,
            "asr": original_text,
            "wer": word_error_rate(case["transcript"], original_text),
        }

    runs = []
    grouped = defaultdict(list)
    for case in cases:
        case_id = case["case_id"]
        for strength in args.conditions:
            print(f"running {case_id} strength={strength}", flush=True)
            generated_path, metrics = service.generate_anonymized_audio(
                case["audio_path"],
                strength=int(strength),
                seed=args.seed,
            )
            persistent_path = (
                args.output_dir / f"{case_id}_s{int(strength)}.wav"
            )
            shutil.copyfile(generated_path, persistent_path)
            anonymized_asr = whisper.transcribe(persistent_path)
            anonymized_ecapa = ecapa.embedding(persistent_path)
            ecapa_cosine = cosine(
                original_cache[case_id]["ecapa"],
                anonymized_ecapa,
            )
            wer = word_error_rate(case["transcript"], anonymized_asr)
            row = {
                "case_id": case_id,
                "speaker_id": case["speaker_id"],
                "strength": int(strength),
                "transcript": case["transcript"],
                "original_asr": original_cache[case_id]["asr"],
                "original_wer": original_cache[case_id]["wer"],
                "anonymized_asr": anonymized_asr,
                "wer": wer,
                "campplus_cosine": metrics[
                    "cosine_source_vs_anonymized_output"
                ],
                "pseudo_vs_output_cosine": metrics[
                    "cosine_pseudo_vs_anonymized_output"
                ],
                "ecapa_cosine": ecapa_cosine,
                "privacy_gap_ecapa": 1.0 - ecapa_cosine,
                "conversion_seconds": metrics["conversion_seconds"],
                "duration_seconds": metrics["duration_seconds"],
                "audio_path": str(persistent_path),
            }
            runs.append(row)
            grouped[int(strength)].append(row)

    summary = []
    for strength in sorted(grouped):
        rows = grouped[strength]
        summary.append(
            {
                "strength": strength,
                "mean_campplus_cosine": float(
                    np.mean([row["campplus_cosine"] for row in rows])
                ),
                "mean_ecapa_cosine": float(
                    np.mean([row["ecapa_cosine"] for row in rows])
                ),
                "mean_privacy_gap_ecapa": float(
                    np.mean([row["privacy_gap_ecapa"] for row in rows])
                ),
                "mean_wer": float(np.mean([row["wer"] for row in rows])),
                "mean_conversion_seconds": float(
                    np.mean([row["conversion_seconds"] for row in rows])
                ),
            }
        )

    payload = {
        "cases": cases,
        "strengths": args.conditions,
        "seed": args.seed,
        "speaker_model": "speechbrain/spkrec-ecapa-voxceleb",
        "asr_model": "openai/whisper-tiny",
        "original_asr_baseline": {
            case_id: {
                "text": value["asr"],
                "wer": value["wer"],
            }
            for case_id, value in original_cache.items()
        },
        "runs": runs,
        "summary": summary,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(payload, args.output_json.with_suffix(".md"))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
