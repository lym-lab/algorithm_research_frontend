"""
Independent Pretrained d-vector (GE2E) Speaker Verification Evaluator.
Uses yistLin/dvector TorchScript checkpoints (dvector-step250000.pt + log_melspectrogram.pt)
with cross-platform (Windows & Linux) preprocessing (no SoX runtime required).
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve


class DVectorVerifier:
    def __init__(self, checkpoint_dir: str, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dvec_path = os.path.join(checkpoint_dir, "dvector-step250000.pt")
        mel_path = os.path.join(checkpoint_dir, "log_melspectrogram.pt")

        if not os.path.exists(dvec_path):
            raise FileNotFoundError(f"Missing dvector checkpoint: {dvec_path}")
        if not os.path.exists(mel_path):
            raise FileNotFoundError(f"Missing log_melspectrogram checkpoint: {mel_path}")

        self.dvector = torch.jit.load(dvec_path, map_location=self.device).eval()
        self.log_mel = torch.jit.load(mel_path, map_location="cpu").eval()
        self.sample_rate = 16000

    def _preprocess_wav(self, wav: np.ndarray, sr: int) -> torch.Tensor:
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        wav = wav.astype(np.float32)
        if sr != self.sample_rate:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sample_rate)
        wav, _ = librosa.effects.trim(wav, top_db=20)
        peak = np.max(np.abs(wav))
        if peak > 1e-6:
            wav = wav / peak * 0.95
        if len(wav) < int(0.4 * self.sample_rate):
            wav = np.pad(wav, (0, int(0.4 * self.sample_rate) - len(wav)))
        return torch.from_numpy(wav).unsqueeze(0)  # [1, L]

    @torch.no_grad()
    def embed_wav(self, wav: np.ndarray, sr: int) -> np.ndarray:
        wav_t = self._preprocess_wav(wav, sr)
        mel = self.log_mel(wav_t)  # [frames, mel_dim]
        if mel.ndim == 3:
            mel = mel.squeeze(0)
        emb = self.dvector.embed_utterance(mel.to(self.device))
        emb = F.normalize(emb, p=2, dim=-1)
        return emb.cpu().numpy()

    @torch.no_grad()
    def embed_file(self, audio_path: str) -> np.ndarray:
        wav, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        return self.embed_wav(wav, sr)

    @staticmethod
    def cosine_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
        e1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
        e2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
        return float(np.dot(e1, e2))

    def verify_files(self, path_a: str, path_b: str, threshold: float = 0.657) -> Tuple[float, bool]:
        sim = self.cosine_similarity(self.embed_file(path_a), self.embed_file(path_b))
        return sim, (sim >= threshold)

    def calibrate_eer(
        self,
        speaker_to_files: Dict[str, List[str]],
        seed: int = 42,
    ) -> Tuple[float, float, List[float], List[float]]:
        """Compute EER and optimal threshold on a speaker corpus (same protocol as paper Section IV-A)."""
        rng = np.random.default_rng(seed)
        spk_embs: Dict[str, List[np.ndarray]] = {}
        for spk, files in speaker_to_files.items():
            embs = [self.embed_file(f) for f in files]
            if len(embs) >= 2:
                spk_embs[spk] = embs

        spks = sorted(spk_embs.keys())
        pos_scores: List[float] = []
        neg_scores: List[float] = []

        for spk in spks:
            embs = spk_embs[spk]
            n = len(embs)
            for i in range(n):
                for j in range(i + 1, n):
                    pos_scores.append(self.cosine_similarity(embs[i], embs[j]))
                # Match number of negatives per utterance
                other_spks = [s for s in spks if s != spk]
                chosen = rng.choice(other_spks, size=min(n - 1, len(other_spks)), replace=False)
                for os_id in chosen:
                    oe = spk_embs[os_id][int(rng.integers(0, len(spk_embs[os_id])))]
                    neg_scores.append(self.cosine_similarity(embs[i], oe))

        labels = np.array([1] * len(pos_scores) + [0] * len(neg_scores))
        scores = np.array(pos_scores + neg_scores)
        fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fnr - fpr)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        threshold = float(thresholds[idx])
        return eer, threshold, pos_scores, neg_scores
