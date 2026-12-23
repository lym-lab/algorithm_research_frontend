"""Objective metrics: CAM++/ECAPA speaker similarity, Whisper WER, loudness, clipping.

The raw float32 waveform saved before PCM16 export is measured separately so
that vocoder-internal clipping can be distinguished from export clipping.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio

from .paths import CAMPPUS_CHECKPOINT, CORE_REPO, ECAPA_DIR, WHISPER_DIR


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def word_error_rate(reference: str, hypothesis: str) -> dict:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return {"wer": None, "ref_words": 0, "substitutions": 0, "deletions": 0, "insertions": 0}
    n, m = len(ref), len(hyp)
    # dp[i][j] = (errors, subs, dels, ins) for ref[:i] vs hyp[:j]
    dp = [[(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                continue
            sub = dp[i - 1][j - 1]
            dele = dp[i - 1][j]
            ins = dp[i][j - 1]
            best = min(
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                key=lambda x: (x[0], x[1] + x[2], x[3]),
            )
            dp[i][j] = best
    errors, subs, dels, inss = dp[n][m]
    return {
        "wer": round(errors / n, 6),
        "ref_words": n,
        "substitutions": subs,
        "deletions": dels,
        "insertions": inss,
    }


def float_stats(audio: np.ndarray) -> dict:
    audio = np.asarray(audio, dtype=np.float32)
    absolute = np.abs(audio)
    peak = float(absolute.max()) if absolute.size else 0.0
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
    return {
        "samples": int(audio.size),
        "peak": round(peak, 6),
        "peak_dbfs": round(20 * np.log10(max(peak, 1e-12)), 3),
        "rms_dbfs": round(20 * np.log10(max(rms, 1e-12)), 3),
        "abs_gt1_ratio": round(float(np.mean(absolute > 1.0)), 6),
        "abs_ge0999_ratio": round(float(np.mean(absolute >= 0.999)), 6),
        "abs_gt095_ratio": round(float(np.mean(absolute > 0.95)), 6),
    }


def audio_stats(path: Path) -> dict:
    x, sr = sf.read(path, always_2d=False)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    stats = float_stats(x)
    rms = float(np.sqrt(np.mean(x ** 2) + 1e-12))
    peak = float(np.max(np.abs(x)) + 1e-12)
    return {
        "sample_rate": int(sr),
        "duration_sec": round(len(x) / sr, 3),
        "rms_dbfs": round(20 * np.log10(rms), 2),
        "peak_dbfs": round(20 * np.log10(peak), 2),
        "clipped_ratio": round(float(np.mean(np.abs(x) >= 0.999)), 6),
        "clipped_gt1_ratio": round(float(np.mean(np.abs(x) > 1.0)), 6),
        "silent_ratio": round(float(np.mean(np.abs(x) < 1e-4)), 6),
        "sha256": sha256_file(path),
        "float": stats,
    }


def load_mono(path: Path, sr: int = 16000) -> np.ndarray:
    wave, _ = librosa.load(path, sr=sr, mono=True)
    return np.asarray(wave, dtype=np.float32)


def integrated_lufs(wave: np.ndarray, sr: int) -> float | None:
    try:
        import pyloudnorm
    except ImportError:
        return None
    if wave.size < int(0.4 * sr):
        return None
    meter = pyloudnorm.Meter(sr)
    value = float(meter.integrated_loudness(np.asarray(wave, dtype=np.float64)))
    return round(value, 3) if np.isfinite(value) else None


class SpeakerEmbedder:
    name = "campplus"

    def __init__(self, checkpoint: Path = CAMPPUS_CHECKPOINT, device: str = "cpu"):
        sys.path.insert(0, str(CORE_REPO))
        from modules.campplus.DTDNN import CAMPPlus

        self.device = torch.device(device)
        self.model = CAMPPlus(feat_dim=80, embedding_size=192)
        state = torch.load(checkpoint, map_location="cpu", mmap=True)
        remapped = {
            k.replace("xvector.stats", "stats").replace("xvector.dense", "dense"): v
            for k, v in state.items()
        }
        missing, unexpected = torch.nn.Module.load_state_dict(self.model, remapped, strict=False)
        matched = len(self.model.state_dict()) - len(missing)
        if matched == 0:
            raise RuntimeError("CAM++ checkpoint did not match any model weight")
        print(f"CAM++ loaded: matched={matched} missing={len(missing)} unexpected={len(unexpected)}")
        self.model.to(self.device).eval()
        self._cache: dict[tuple[str, float], torch.Tensor] = {}

    @torch.no_grad()
    def embedding(self, wav_path: Path) -> torch.Tensor:
        stat = wav_path.stat()
        key = (str(wav_path), stat.st_mtime)
        if key in self._cache:
            return self._cache[key]
        wav = load_mono(wav_path)
        feat = torchaudio.compliance.kaldi.fbank(
            torch.tensor(wav).unsqueeze(0),
            num_mel_bins=80,
            dither=0,
            sample_frequency=16000,
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.model(feat.unsqueeze(0).to(self.device), torch.LongTensor([feat.size(0) // 2]))
        emb = torch.nn.functional.normalize(emb, dim=-1).squeeze(0).cpu()
        self._cache[key] = emb
        return emb

    def cosine(self, a: Path, b: Path) -> float:
        return float(torch.dot(self.embedding(a), self.embedding(b)))


class EcapaEmbedder:
    """SpeechBrain ECAPA-TDNN trained on VoxCeleb, independent of CAM++."""

    name = "ecapa"

    def __init__(self, model_dir: Path = ECAPA_DIR, device: str = "cpu"):
        from speechbrain.inference.speaker import EncoderClassifier

        if not (model_dir / "embedding_model.ckpt").exists():
            raise FileNotFoundError(
                f"ECAPA checkpoint not found under {model_dir}; run scripts/fetch_ecapa.sh"
            )
        model_dir = model_dir.resolve()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.device = torch.device(device)
        self.model = EncoderClassifier.from_hparams(
            source=str(model_dir),
            savedir=str(model_dir),
            overrides={"pretrained_path": str(model_dir)},
            run_opts={"device": str(self.device)},
        )
        self.model.eval()
        self._cache: dict[tuple[str, float], torch.Tensor] = {}

    @torch.no_grad()
    def embedding(self, wav_path: Path) -> torch.Tensor:
        stat = wav_path.stat()
        key = (str(wav_path), stat.st_mtime)
        if key in self._cache:
            return self._cache[key]
        wav = torch.from_numpy(load_mono(wav_path)).unsqueeze(0).to(self.device)
        emb = self.model.encode_batch(wav).squeeze().detach().cpu()
        emb = torch.nn.functional.normalize(emb.reshape(-1), dim=-1)
        self._cache[key] = emb
        return emb

    def cosine(self, a: Path, b: Path) -> float:
        return float(torch.dot(self.embedding(a), self.embedding(b)))


class WhisperTranscriber:
    def __init__(self, model_dir: Path = WHISPER_DIR, device: str | None = None):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                f"Whisper model not found under {model_dir}; run scripts/fetch_whisper_small_en.sh"
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=self.dtype,
        ).to(self.device).eval()

    @torch.no_grad()
    def transcribe(self, wav_path: Path) -> str:
        audio = load_mono(wav_path)
        features = self.processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        features = features.to(device=self.device, dtype=self.dtype)
        token_ids = self.model.generate(features, max_new_tokens=256, num_beams=1, do_sample=False)
        return self.processor.batch_decode(token_ids, skip_special_tokens=True)[0].strip()


class MetricComputer:
    def __init__(self, whisper_model: Path = WHISPER_DIR, whisper_device: str | None = None,
                 enable_ecapa: bool = True):
        self.embedders: list[SpeakerEmbedder | EcapaEmbedder] = [SpeakerEmbedder()]
        if enable_ecapa:
            self.embedders.append(EcapaEmbedder())
        self.whisper = WhisperTranscriber(whisper_model, whisper_device)
        self._source_cache: dict[tuple[str, float], dict] = {}

    def _source_metrics(self, path: Path) -> dict:
        stat = path.stat()
        key = (str(path), stat.st_mtime)
        if key not in self._source_cache:
            wave = load_mono(path)
            stats = audio_stats(path)
            self._source_cache[key] = {
                "stats": stats,
                "lufs": integrated_lufs(wave, 16000),
            }
        return self._source_cache[key]

    def evaluate(self, source_wav: Path, output_wav: Path, transcript: str,
                 raw_path: Path | None = None,
                 ar_target_path: Path | None = None) -> dict:
        source_stats = audio_stats(source_wav)
        output_stats = audio_stats(output_wav)
        output_wave = load_mono(output_wav)

        source_extra = self._source_metrics(source_wav)
        similarities = {}
        for embedder in self.embedders:
            key = "cam_similarity" if embedder.name == "campplus" else f"{embedder.name}_similarity"
            similarities[key] = round(embedder.cosine(source_wav, output_wav), 6)
        target_similarities = {}
        if ar_target_path is not None and Path(ar_target_path).exists():
            for embedder in self.embedders:
                key = "cam_similarity" if embedder.name == "campplus" else f"{embedder.name}_similarity"
                target_similarities[f"ar_target_{key}"] = round(
                    embedder.cosine(Path(ar_target_path), output_wav), 6
                )

        hypothesis = self.whisper.transcribe(output_wav)
        wer = word_error_rate(transcript, hypothesis)
        duration_ratio = output_stats["duration_sec"] / source_stats["duration_sec"]

        raw = None
        if raw_path is not None and Path(raw_path).exists():
            raw_array = np.load(raw_path)
            raw = float_stats(raw_array)
            raw["lufs"] = integrated_lufs(raw_array, output_stats["sample_rate"])

        return {
            **similarities,
            "ar_target_cam_similarity": target_similarities.get("campplus_similarity"),
            "ar_target_ecapa_similarity": target_similarities.get("ecapa_similarity"),
            "wer": wer["wer"],
            "ref_words": wer["ref_words"],
            "substitutions": wer["substitutions"],
            "deletions": wer["deletions"],
            "insertions": wer["insertions"],
            "transcript_hypothesis": hypothesis,
            "duration_ratio": round(duration_ratio, 4),
            "source_duration_sec": source_stats["duration_sec"],
            "output_duration_sec": output_stats["duration_sec"],
            "output_sample_rate": output_stats["sample_rate"],
            "rms_dbfs": output_stats["rms_dbfs"],
            "peak_dbfs": output_stats["peak_dbfs"],
            "clipped_ratio": output_stats["clipped_ratio"],
            "clipped_gt1_ratio": output_stats["clipped_gt1_ratio"],
            "silent_ratio": output_stats["silent_ratio"],
            "output_lufs": integrated_lufs(output_wave, output_stats["sample_rate"]),
            "source_lufs": source_extra["lufs"],
            "source_rms_dbfs": source_stats["rms_dbfs"],
            "source_peak_dbfs": source_stats["peak_dbfs"],
            "source_clipped_ratio": source_stats["clipped_ratio"],
            "raw_peak": raw["peak"] if raw else None,
            "raw_peak_dbfs": raw["peak_dbfs"] if raw else None,
            "raw_rms_dbfs": raw["rms_dbfs"] if raw else None,
            "raw_lufs": raw["lufs"] if raw else None,
            "raw_abs_gt1_ratio": raw["abs_gt1_ratio"] if raw else None,
            "raw_abs_ge0999_ratio": raw["abs_ge0999_ratio"] if raw else None,
            "raw_abs_gt095_ratio": raw["abs_gt095_ratio"] if raw else None,
            "ar_target_path": str(ar_target_path) if ar_target_path else None,
        }